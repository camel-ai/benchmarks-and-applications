# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========

"""M3-Bench integration for CAMEL-AI.

This module ports the essential logic from the public Open-M3-Bench project
while replacing the original bespoke model and MCP client stacks with CAMEL's
native abstractions. The benchmark focuses on multi-round MCP tool usage and
reuses the same prompting strategy defined by the reference pipeline.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple, Set

from camel.agents import ChatAgent
from camel.benchmarks.base import BaseBenchmark
from camel.logger import get_logger
from camel.messages import BaseMessage
from camel.models import BaseModelBackend, ModelManager
from camel.toolkits import FunctionTool
from camel.utils.mcp_client import MCPClient, create_mcp_client
from camel.types import OpenAIBackendRole

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Utility helpers shared across the runner and benchmark.
# ---------------------------------------------------------------------------

THINK = ("<think>", "</think>")
TOOL_BOX = ("<|begin_of_box|>", "<|end_of_box|>")
IMAGE_REF_PATTERN = re.compile(r"file=([^\s]+)")


def strip_think(text: str) -> str:
    r"""Remove the optional <think> block from a model response."""
    start, end = map(re.escape, THINK)
    return re.sub(f"{start}.*?{end}", "", text or "", flags=re.DOTALL).strip()


def strip_tool_box(text: str) -> str:
    r"""Remove tool box wrappers used by some MCP-enabled models (e.g. GLM-4.5v).
    Kept for compatibility with original M3-Bench logic.
    """
    start, end = map(re.escape, TOOL_BOX)
    match = re.search(f"{start}(.*?){end}", text or "", flags=re.DOTALL)
    if match:
        return (match.group(1) or "").strip()
    return (text or "").strip()


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    r"""Parse JSON tool calls from model output."""
    content = (text or "").strip()
    if not content:
        return []

    fenced = re.search(r"```[a-zA-Z0-9_-]*\n([\s\S]*?)\n```", content)
    if fenced:
        content = fenced.group(1).strip()

    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return []

    if isinstance(payload, dict) and isinstance(payload.get("tool_calls"), list):
        candidates = payload["tool_calls"]
    elif isinstance(payload, list):
        candidates = payload
    else:
        return []

    parsed: List[Dict[str, Any]] = []
    for item in candidates:
        if isinstance(item, dict) and "name" in item and "arguments" in item:
            parsed.append(item)
    return parsed


def extract_selected_tools(output: str, all_tools: Iterable[str]) -> List[str]:
    r"""Extract tool names mentioned in the model's planning output."""
    found: List[str] = []
    text = output or ""
    for name in all_tools:
        pattern = re.compile(rf"(^|[\"\n\r\t ,]){re.escape(name)}\s*:\s", re.IGNORECASE)
        quoted = re.compile(
            rf"(^|[\"\n\r\t ,])\"{re.escape(name)}\"\s*:\s", re.IGNORECASE
        )
        if pattern.search(text) or quoted.search(text):
            found.append(name)

    uniq: List[str] = []
    seen: set[str] = set()
    for qn in found:
        if qn not in seen:
            uniq.append(qn)
            seen.add(qn)
    return uniq


def to_image_paths(uploaded: Optional[List[str]]) -> List[str]:
    if not uploaded:
        return []
    return [
        str(Path(path).resolve()) for path in uploaded if isinstance(path, str) and path
    ]


# MCP host wrapper built on top of CAMEL's ``create_mcp_client`` helper.
# ---------------------------------------------------------------------------


@dataclass
class MCPToolSpec:
    server: str
    name: str
    description: str
    schema: Dict[str, Any]
    client: MCPClient


class CamelMCPHost:
    r"""Manage multiple MCP clients defined via CAMEL or Open-M3 config files."""

    def __init__(self, config_path: str, timeout: Optional[float] = None):
        self.config_path = Path(config_path)
        self.timeout = timeout
        self.exit_stack = AsyncExitStack()
        self.clients: Dict[str, MCPClient] = {}
        self.tools: Dict[str, MCPToolSpec] = {}
        # Cache for FunctionTool objects
        self._camel_tools_cache: Dict[str, FunctionTool] = {}

    async def start(self) -> None:
        if not self.config_path.exists():
            raise FileNotFoundError(f"MCP config file not found: {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)

        servers = config_data.get("mcpServers") or config_data.get("servers") or {}
        if not isinstance(servers, dict):
            raise ValueError("Invalid MCP config: `servers` must be a dict")

        # Determine base directory for relative paths in config
        base_dir = self.config_path.parent.resolve()

        for name, cfg in servers.items():
            if not isinstance(cfg, dict):
                continue
            if cfg.get("disabled"):
                continue

            # Ensure CWD is set for stdio servers if not explicitly provided
            # This is critical for relative paths in arguments (e.g. "args": ["servers/weather.py"])
            if "command" in cfg and not cfg.get("cwd"):
                cfg["cwd"] = str(base_dir)

            client = create_mcp_client(cfg, timeout=self.timeout)
            client = await self.exit_stack.enter_async_context(client)
            self.clients[name] = client

            list_result = await client.list_mcp_tools()
            tool_list = list_result.tools if list_result else []
            for tool in tool_list:
                qualified_name = f"{name}/{tool.name}"
                spec = MCPToolSpec(
                    server=name,
                    name=tool.name,
                    description=tool.description or "",
                    schema=tool.inputSchema or {},
                    client=client,
                )
                self.tools[qualified_name] = spec

        logger.info(
            "Connected to %d MCP servers, exposing %d tools.",
            len(self.clients),
            len(self.tools),
        )

    async def stop(self) -> None:
        await self.exit_stack.aclose()

    def list_all_tool_names(self) -> List[str]:
        return sorted(self.tools.keys())

    def describe_tools(self, names: Iterable[str]) -> List[str]:
        descriptions = []
        for name in names:
            spec = self.tools.get(name)
            if not spec:
                continue
            descriptions.append(f"{name}: {spec.description}")
        return descriptions

    def select_tools_for(self, query: str, k: int = 6) -> List[str]:
        """Naive lexical matching for fallback tool selection."""
        uq = query.lower()
        scored: List[Tuple[int, str]] = []
        for qualified_name, spec in self.tools.items():
            haystack = " ".join(
                [
                    qualified_name,
                    spec.name,
                    spec.description,
                    json.dumps(spec.schema, ensure_ascii=False),
                ]
            ).lower()
            tokens = set(re.findall(r"[a-z0-9_]+", uq))
            score = sum(1 for token in tokens if token in haystack)
            scored.append((score, qualified_name))

        scored.sort(key=lambda item: item[0], reverse=True)
        filtered = [name for score, name in scored[:k] if score > 0]
        if filtered:
            return filtered
        return list(self.tools.keys())[: min(k, len(self.tools))]

    def get_function_tool(self, qualified_name: str) -> FunctionTool:
        """Get or create a CAMEL FunctionTool for the given qualified name."""
        if qualified_name in self._camel_tools_cache:
            return self._camel_tools_cache[qualified_name]

        if qualified_name not in self.tools:
            raise ValueError(f"Unknown tool: {qualified_name}")

        spec = self.tools[qualified_name]

        # We need to adapt the MCP tool to a CAMEL FunctionTool.
        # This logic is adapted from MCPClient.generate_function_from_mcp_tool
        # but handles the qualified naming and specific client instance.

        # Create an async wrapper function
        async def async_mcp_call(**kwargs) -> str:
            try:
                # Call using the client, but pass the ORIGINAL tool name (without server prefix)
                result = await spec.client.call_tool(spec.name, kwargs)
            except Exception as e:
                logger.error(f"Failed to call MCP tool '{qualified_name}': {e!s}")
                raise e

            if not result.content or len(result.content) == 0:
                return "No data available for this request."

            # Handle different content types - simplified string conversion
            bundle = {"text_parts": [], "json_parts": [], "images": []}
            content_list = getattr(result, "content", []) or []

            for content in content_list:
                ctype = getattr(content, "type", None)
                if ctype == "text":
                    bundle["text_parts"].append(getattr(content, "text", ""))
                elif ctype == "json":
                    bundle["json_parts"].append(getattr(content, "data", {}))
                elif ctype == "image":
                    if hasattr(content, "data") and isinstance(content.data, str):
                        bundle["images"].append(content.data)

            if bundle["json_parts"] or bundle["images"]:
                return json.dumps(bundle, ensure_ascii=False)
            if bundle["text_parts"]:
                return "\n\n".join(bundle["text_parts"])
            return "[no textual content]"

        # Create the sync wrapper for fallback if needed (though we aim for async)
        def dummy_func(**kwargs):
            raise RuntimeError("This tool is async-only in this benchmark context.")

        # Attach async_call for ChatAgent to discover
        dummy_func.async_call = async_mcp_call  # type: ignore[attr-defined]

        # Build schema
        openai_schema = {
            "type": "function",
            "function": {
                "name": qualified_name,
                "description": spec.description or "No description provided.",
                "parameters": {
                    "type": "object",
                    "properties": spec.schema.get("properties", {}),
                    "required": spec.schema.get("required", []),
                    "additionalProperties": False,
                },
            },
        }

        camel_tool = FunctionTool(
            dummy_func,
            openai_tool_schema=openai_schema,
        )
        self._camel_tools_cache[qualified_name] = camel_tool
        return camel_tool


# ---------------------------------------------------------------------------
# M3BenchAgent: A specialized agent for M3-Bench tasks
# ---------------------------------------------------------------------------


class M3BenchAgent(ChatAgent):
    """
    A specialized ChatAgent that implements the M3-Bench execution logic:
    1. Plan: Select tools based on descriptions.
    2. Act: Dynamically load selected tools and execute them concurrently.
    """

    def __init__(
        self,
        system_message: BaseMessage,
        model: BaseModelBackend,
        host: CamelMCPHost,
        max_step: int,
        max_concurrent: int,
        top_tools: int,
        max_new_tokens: int,
    ):
        super().__init__(system_message, model=model)
        self.host = host
        self.max_step = max_step
        self.max_concurrent = max_concurrent
        self.top_tools = top_tools
        self.model_driver_max_tokens = max_new_tokens

        # We need to access model config to set max tokens if needed,
        # similar to CamelModelDriver logic
        if isinstance(self.model_backend.model_config_dict, dict):
            # Fix: Some newer models (e.g. o1, gpt-5-nano) deprecate 'max_tokens' in favor of 'max_completion_tokens'
            # We set 'max_completion_tokens' and ensure 'max_tokens' is removed to avoid API errors.
            self.model_backend.model_config_dict["max_completion_tokens"] = (
                max_new_tokens
            )
            self.model_backend.model_config_dict.pop("max_tokens", None)

    async def astep_concurrent(
        self,
        history: List[Dict[str, str]],
        last_user: str,
        uploaded_file_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the multi-round task with concurrent tool execution.
        """
        image_paths = to_image_paths(uploaded_file_paths)
        all_tool_names = self.host.list_all_tool_names()

        # Initialize memory with history
        self.reset()
        for msg in history:
            role_type = (
                OpenAIBackendRole.USER
                if msg["role"] == "user"
                else OpenAIBackendRole.ASSISTANT
            )
            if msg["role"] == "system":
                # We handle system message via step argument or dynamic replacement
                pass
            else:
                # Note: This simple history loading might need better handling for images
                # if they were part of history. For M3Bench, history usually starts empty
                # or contains text. Image handling is explicit below.
                self.update_memory(
                    BaseMessage.make_user_message("User", msg["content"]), role_type
                )

        round_groups: List[List[Dict[str, Any]]] = []
        dialogues: List[Dict[str, Any]] = []
        results_flat: List[Tuple[Dict[str, Any], str]] = []

        for step_idx in range(1, self.max_step + 1):
            # --- Phase 1: Planning / Tool Selection ---
            tool_lines = self.host.describe_tools(all_tool_names)
            prepare_system_text = "".join(
                (
                    "You are an assistant with MCP tool invocation capability. "
                    "You must call one or more MCP tools, possibly in multiple "
                    "rounds, to complete the task. Consider necessary steps and "
                    "avoid redundant tool calls.\n",
                    f"This is round {step_idx} of {self.max_step}. Decide which "
                    "tools to use for this round using the following template:\n"
                    '"server/tool: <description> \\n Args: <arguments (type): description> '
                    '\\n Returns: <returns(type): description>"\n',
                    "List of all available tools:\n" + "\n".join(tool_lines),
                )
            ).strip()

            # Temporarily switch system message for planning
            self._system_message = BaseMessage.make_assistant_message(
                role_name="System", content=prepare_system_text
            )

            current_history, _ = self.memory.get_context()

            # Replace/Add system message
            plan_messages = [{"role": "system", "content": prepare_system_text}]
            # Convert OpenAI messages back to dicts if needed, or just append
            # current_history is List[OpenAIMessage] (dicts)
            plan_messages.extend(current_history)

            loop = asyncio.get_event_loop()

            # Run generation for Planning
            prep_response = await loop.run_in_executor(
                None, lambda: self.model_backend.run(plan_messages)
            )

            prep_visible = prep_response.choices[0].message.content or ""
            prep_visible = strip_think(prep_visible)

            selected_tools_names = extract_selected_tools(prep_visible, all_tool_names)
            if not selected_tools_names:
                selected_tools_names = self.host.select_tools_for(
                    last_user, self.top_tools
                )

            selected_desc = self.host.describe_tools(selected_tools_names)

            # --- Phase 2: Execution / Acting ---

            # Dynamic Tool Loading
            current_round_tools = []
            for tname in selected_tools_names:
                current_round_tools.append(self.host.get_function_tool(tname))

            # Update Agent's tools
            # We can replace _internal_tools and _external_tool_schemas
            self._internal_tools = {
                t.get_function_name(): t for t in current_round_tools
            }
            self._external_tool_schemas = {
                t.get_function_name(): t.openai_tool_schema for t in current_round_tools
            }

            image_section = ""
            if image_paths:
                img_lines = [f"- path: {path}" for path in image_paths]
                image_section = "image list:\n" + "\n".join(img_lines)

            work_system_text = (
                "Execute the selected tools for this round. "
                f"Return STRICT JSON ONLY with a top-level key 'tool_calls' "
                f"containing 1 to {self.max_concurrent} items. "
                'Each item must be {"name": "server/tool", '
                '"arguments": { ... }}.\n'
                "Do NOT include markdown fences or any prose.\n"
                "Selected tools:\n"
                + "\n".join(selected_desc)
                + (f"\n{image_section}" if image_section else "")
            )

            # Now we use the Agent's step logic, but we need to inject the work_system_text
            # and ensure we handle the tool calls concurrently.
            # Since ChatAgent doesn't support concurrent tool calls natively in step(),
            # we will INTERCEPT the model response before ChatAgent executes tools,
            # execute them ourselves concurrently, and then feed the results back.

            # To do this, we can call model_backend.run() manually again, using the Agent's memory + work system prompt
            work_messages = [
                {"role": "system", "content": work_system_text}
            ] + current_history

            # Using run_in_executor to handle synchronous model_backend.run
            work_response = await loop.run_in_executor(
                None, lambda: self.model_backend.run(work_messages)
            )

            work_visible = work_response.choices[0].message.content or ""
            work_visible = strip_think(work_visible)

            # Manual parsing to handle M3-Bench specific JSON format quirks
            tool_calls_data = parse_tool_calls(work_visible)

            # Retry logic
            if not tool_calls_data:
                work_visible = strip_tool_box(work_visible)
                tool_calls_data = parse_tool_calls(work_visible)

            if not tool_calls_data:
                # Retry prompt
                retry_messages = work_messages + [
                    {
                        "role": "system",
                        "content": "Reminder: The previous tool call output was invalid. Reply with STRICT JSON including 'tool_calls'.",
                    }
                ]

                work_response = await loop.run_in_executor(
                    None, lambda: self.model_backend.run(retry_messages)
                )

                work_visible = work_response.choices[0].message.content or ""
                work_visible = strip_tool_box(strip_think(work_visible))
                tool_calls_data = parse_tool_calls(work_visible)

            if not tool_calls_data:
                # Fail this round
                dialogues.append(
                    {"prepare": prep_visible, "work": {"tool_calls": []}, "end": "no"}
                )
                # Record error in memory
                self.update_memory(
                    BaseMessage.make_assistant_message(
                        "Assistant",
                        "[TOOL_ERROR] No valid JSON tool_calls were produced.",
                    ),
                    OpenAIBackendRole.ASSISTANT,
                )
                continue

            tool_calls_data = tool_calls_data[: self.max_concurrent]

            # --- Concurrent Execution ---
            # We need to execute these tools. We have the FunctionTools in current_round_tools.

            async def execute_tool_wrapper(call_def: Dict[str, Any]):
                name = call_def["name"]
                args = call_def.get("arguments", {}) or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}

                # Find the tool
                tool = self._internal_tools.get(name)
                result_str = ""
                if not tool:
                    result_str = f"[Tool error] Unknown tool: {name}"
                else:
                    try:
                        # Use async_call if available
                        if hasattr(tool.func, "async_call"):
                            result_str = await tool.func.async_call(**args)
                        else:
                            # Fallback to sync call (should not happen with our setup)
                            result_str = tool(**args)
                    except Exception as e:
                        result_str = f"[Tool error] {e}"

                return call_def, result_str

            # Run concurrently
            results = await asyncio.gather(
                *[execute_tool_wrapper(tc) for tc in tool_calls_data]
            )

            # --- Update Memory & Result Tracking ---
            aggregated_text: List[str] = []
            round_entries: List[Dict[str, Any]] = []

            # We need to record:
            # 1. The assistant's thought/tool_calls (work_visible)
            # 2. The tool results

            # Record Assistant Message (Tools Request)
            # We reconstruct it to match what happened
            # Note: M3-Bench format usually just appends results.
            # But for Agent memory, we should be proper.
            self.update_memory(
                BaseMessage.make_assistant_message("Assistant", work_visible),
                OpenAIBackendRole.ASSISTANT,
            )

            for tc, tool_result in results:
                aggregated_text.append(tool_result)
                entry = dict(tc)
                entry["result"] = tool_result
                round_entries.append(entry)
                results_flat.append((tc, tool_result))

                # Record Tool Output in Memory
                # We use a generic Function message or User message depending on how we want the model to see it.
                # Standard OpenAI is Function message.
                # But here we just append the text as the M3-Bench logic does?
                # "history.append({"role": "assistant", "content": "\n\n".join(aggregated_text)})"
                # Wait, the original code appended TOOL RESULTS as an ASSISTANT message?
                # checking line 533: history.append({"role": "assistant", "content": "\n\n".join(aggregated_text)})
                # Yes, original M3-Bench appends tool outputs as Assistant message (odd, but we follow to keep prompt consistent).

            if aggregated_text:
                self.update_memory(
                    BaseMessage.make_assistant_message(
                        "Assistant", "\n\n".join(aggregated_text)
                    ),
                    OpenAIBackendRole.ASSISTANT,
                )

            if round_entries:
                round_groups.append(round_entries)

            # --- Phase 3: Completion Check ---
            end_system = (
                "If the task can be considered complete based on the current "
                f"tool results and the question \"{last_user}\", reply 'yes', "
                "otherwise reply 'no'. Output only 'yes' or 'no'."
            )

            check_messages = [{"role": "system", "content": end_system}]
            # Get current memory again
            current_history_check, _ = self.memory.get_context()
            check_messages.extend(current_history_check)

            end_response = await loop.run_in_executor(
                None, lambda: self.model_backend.run(check_messages)
            )

            end_visible = end_response.choices[0].message.content or ""
            end_visible = strip_think(end_visible).strip().lower()
            yn = "yes" if end_visible.startswith("y") else "no"

            dialogues.append(
                {
                    "prepare": prep_visible,
                    "work": {"tool_calls": tool_calls_data},
                    "end": yn,
                }
            )

            if yn == "yes":
                break

        # Final Summary
        summarize_system = (
            "You are finalizing the conversation. Produce ONLY the final answer in "
            "natural language. Do NOT include <tool_call> tags or mention tools."
        )

        # We assume the last state of memory is good.
        # Add summary system prompt?
        # The original code appends:
        # 1. System: summarize_system
        # 2. User: "Provide the final answer..."

        final_history, _ = self.memory.get_context()
        summary_messages = final_history + [
            {"role": "system", "content": summarize_system},
            {
                "role": "user",
                "content": "Provide the final answer based on the tool results above.",
            },
        ]

        loop = asyncio.get_event_loop()
        final_response = await loop.run_in_executor(
            None, lambda: self.model_backend.run(summary_messages)
        )
        final_visible = final_response.choices[0].message.content or ""
        final_reply = strip_think(final_visible)

        return {
            "round_groups": round_groups,
            "results_flat": results_flat,
            "dialogues": dialogues,
            "final_reply": final_reply,
            "steps": [
                {"step": idx, "calls": group}
                for idx, group in enumerate(round_groups, start=1)
            ],
            "num_step": len(round_groups),
            "max_num_concurrent": max((len(g) for g in round_groups), default=0),
        }


async def run_single_task(
    host: CamelMCPHost,
    model_backend: BaseModelBackend,
    task: Dict[str, Any],
    top_tools: int,
    max_new_tokens: int,
    max_step: int,
    max_concurrent: int,
    image_base_dir: Optional[Path],
    fuzzy: bool,
) -> Dict[str, Any]:
    question = (task.get("question") if fuzzy else task.get("prompt")) or ""
    image_rel = task.get("image") or ""
    task_dir = Path(task.get("__task_base_dir__", "."))
    base_dir = image_base_dir if image_base_dir is not None else task_dir
    image_abs = (base_dir / image_rel).resolve() if image_rel else None

    uploaded_manifest: List[Dict[str, str]] = []
    if image_abs:
        if not image_abs.exists():
            raise FileNotFoundError(f"Image not found: {image_abs}")

        uploaded_manifest.append(
            {"image_id": Path(image_abs).name, "file_path": str(image_abs)}
        )

    if uploaded_manifest:
        image_desc = "\n".join(
            f"- {item['image_id']}: file={item['file_path']}"
            for item in uploaded_manifest
        )
        hint = question + "\n\n[with images]\n" + image_desc
    else:
        hint = question

    # We pass the hint as the first User message to the Agent via 'history' arg in astep_concurrent
    initial_history = [{"role": "user", "content": hint}]

    agent = M3BenchAgent(
        system_message=BaseMessage.make_assistant_message(
            "System", "You are a helpful assistant."
        ),  # Placeholder
        model=model_backend,
        host=host,
        max_step=max_step,
        max_concurrent=max_concurrent,
        top_tools=top_tools,
        max_new_tokens=max_new_tokens,
    )

    result = await agent.astep_concurrent(
        history=initial_history,
        last_user=hint,
        uploaded_file_paths=[item["file_path"] for item in uploaded_manifest],
    )

    return {
        "id": task.get("id"),
        "image": task.get("image"),
        "type": task.get("type"),
        "question": question,
        "steps": result["steps"],
        "num_step": result["num_step"],
        "max_num_concurrent": result["max_num_concurrent"],
        "final_reply": result["final_reply"],
        "dialogue": result["dialogues"],
    }


# ---------------------------------------------------------------------------
# Benchmark implementation.
# ---------------------------------------------------------------------------


def iter_json_files(root: Path) -> List[Path]:
    if root.is_file() and root.suffix.lower() == ".json":
        return [root]
    files = [p for p in root.glob("*.json") if p.is_file()]
    return sorted(files)


def load_tasks_from_file(path: Path) -> List[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    for obj in data:
        if isinstance(obj, dict):
            obj["__task_base_dir__"] = str(path.parent.resolve())
    return data


class M3BenchBenchmark(BaseBenchmark):
    r"""M3-Bench multi-round MCP benchmark."""

    def __init__(
        self,
        data_dir: str,
        save_to: str,
        annotation_path: str,
        image_root: Optional[str],
        mcp_config_path: str,
        processes: int = 1,
        top_tools: int = 4,
        max_step: int = 4,
        max_concurrent: int = 4,
        max_new_tokens: Optional[int] = 16384,
        fuzzy: bool = True,
        host_timeout: Optional[float] = None,
    ):
        super().__init__("m3bench", data_dir, save_to, processes)
        self.annotation_path = Path(annotation_path)
        self.image_root = Path(image_root) if image_root else self.data_dir
        self.mcp_config_path = Path(mcp_config_path)
        self.top_tools = top_tools
        self.max_step = max_step
        self.max_concurrent = max_concurrent
        self.max_new_tokens = max_new_tokens
        self.fuzzy = fuzzy
        self.host_timeout = host_timeout

    def download(self):
        raise NotImplementedError("M3-Bench does not provide an automatic download.")

    def load(self, force_download: bool = False) -> "M3BenchBenchmark":
        if force_download:
            self.download()

        files = iter_json_files(self.annotation_path)
        if not files:
            raise FileNotFoundError(
                f"No JSON annotation files found under {self.annotation_path}"
            )

        tasks: List[Dict[str, Any]] = []
        for file in files:
            tasks.extend(load_tasks_from_file(file))

        self._data["test"] = tasks
        logger.info("Loaded %d tasks from %s.", len(tasks), self.annotation_path)
        return self

    def _prepare_subset(
        self,
        data: List[Dict[str, Any]],
        randomize: bool,
        subset: Optional[int],
    ) -> List[Dict[str, Any]]:
        items = list(data)
        if randomize:
            random.shuffle(items)
        if subset:
            items = items[:subset]
        return items

    def _existing_predictions(self) -> Set[str]:
        if not os.path.exists(self.save_to):
            return set()

        try:
            with open(self.save_to, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    self._results = data
                    # Assuming task ID is unique and stored in "id" field
                    return {item["id"] for item in data if "id" in item}
        except Exception as e:
            logger.warning(f"Failed to read existing predictions: {e}")

        return set()

    async def _run_async(
        self,
        tasks: List[Dict[str, Any]],
        model_backend: BaseModelBackend,
    ) -> None:
        host = CamelMCPHost(
            config_path=str(self.mcp_config_path),
            timeout=self.host_timeout,
        )
        await host.start()

        self._results = []
        finished_ids = self._existing_predictions()

        # Filter out already completed tasks
        tasks_to_run = [t for t in tasks if t.get("id") not in finished_ids]

        if finished_ids:
            logger.info(
                f"Resuming benchmark. Found {len(finished_ids)} completed tasks. {len(tasks_to_run)} remaining."
            )

        try:
            for task in tasks_to_run:
                try:
                    task_result = await run_single_task(
                        host=host,
                        model_backend=model_backend,
                        task=task,
                        top_tools=self.top_tools,
                        max_new_tokens=self.max_new_tokens or 32768,
                        max_step=self.max_step,
                        max_concurrent=self.max_concurrent,
                        image_base_dir=self.image_root,
                        fuzzy=self.fuzzy,
                    )
                    task_result["error"] = None
                    self._results.append(task_result)
                except Exception as exc:
                    logger.warning(
                        "Task %s failed with error: %s",
                        task.get("id"),
                        exc,
                    )
                    import traceback

                    traceback.print_exc()
                    self._results.append(
                        {
                            "id": task.get("id"),
                            "image": task.get("image"),
                            "type": task.get("type"),
                            "question": task.get("question"),
                            "steps": [],
                            "num_step": 0,
                            "max_num_concurrent": 0,
                            "final_reply": "",
                            "dialogue": [],
                            "error": str(exc),
                        }
                    )

                # Save results incrementally after each task
                try:
                    with open(self.save_to, "w", encoding="utf-8") as f:
                        json.dump(self._results, f, indent=2, ensure_ascii=False)
                except Exception as save_exc:
                    logger.warning(f"Failed to save incremental results: {save_exc}")

        finally:
            await host.stop()

    def run(  # type: ignore[override]
        self,
        agent: ChatAgent,
        on: Literal["test"] = "test",
        randomize: bool = False,
        subset: Optional[int] = None,
        *args,
        **kwargs,
    ) -> Dict[str, Any]:
        if on != "test":
            raise ValueError("M3-Bench currently only exposes the 'test' split.")

        if "test" not in self._data:
            self.load()

        data = self._prepare_subset(self._data["test"], randomize, subset)
        if not data:
            raise ValueError("No tasks available to run.")

        backend_obj = getattr(agent, "model_backend", None)
        if isinstance(backend_obj, ModelManager):
            base_backend = backend_obj.current_model
        elif isinstance(backend_obj, BaseModelBackend):
            base_backend = backend_obj
        else:
            raise ValueError(
                "ChatAgent must expose `model_backend` as BaseModelBackend or ModelManager."
            )

        asyncio.run(self._run_async(data, base_backend))

        summary = {
            "total": len(self._results),
            "success": sum(1 for item in self._results if not item.get("error")),
            "results": self._results,
            "save_to": self.save_to,
        }
        return summary
