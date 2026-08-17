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
"""Multi-agent harness entry point."""

from __future__ import annotations

import copy
import json
from typing import Any

from camel.models import ModelFactory

from camel_harness.harness.context import MultiAgentContext
from camel_harness.harness.policy_agent import PolicyChatAgent
from camel_harness.harness.single import LOCAL_MODEL_PLATFORM, LOCAL_MODEL_TYPE
from camel_harness.harness.tool_policy import PlanExecuteAnswerPolicy
from camel_harness.harness.tool_policy import ToolAvailabilityPolicy
from camel_harness.harness.workflow_tool import AbstractWorkflowTool
from camel_harness.harness.workflow_tool import AnswerTool, ExecuteTool, PlanTool


DEFAULT_MAIN_SYSTEM_MESSAGE = """You are a workflow orchestrator.
You can only use the abstract tools provided to you."""

DEFAULT_WORKER_SYSTEM_MESSAGE = """You are a focused worker agent.
Resolve the given subtask using your available task tools when needed.
Return concise findings that the orchestrator can use."""


def run_multi(
    task: str,
    model_url: str | None = None,
    system_message: str | None = None,
    api_key: str = "EMPTY",
    main_model: Any | None = None,
    worker_model: Any | None = None,
    main_model_config_dict: dict[str, Any] | None = None,
    worker_model_config_dict: dict[str, Any] | None = None,
    task_tools: list[Any] | None = None,
    tool_policy: ToolAvailabilityPolicy | None = None,
    max_iteration: int | None = None,
    worker_max_iteration: int | None = None,
    worker_system_message: str | None = None,
) -> dict[str, Any]:
    """Run a policy-gated main agent that delegates concrete work to workers."""
    if main_model is None:
        if model_url is None:
            raise ValueError("model_url is required when main_model is not provided")
        main_model = create_local_model(
            model_url=model_url,
            api_key=api_key,
            model_config_dict=main_model_config_dict,
        )
    if worker_model is None:
        if model_url is None:
            raise ValueError("model_url is required when worker_model is not provided")
        worker_model = create_local_model(
            model_url=model_url,
            api_key=api_key,
            model_config_dict=worker_model_config_dict or main_model_config_dict,
        )

    context = MultiAgentContext(task=task)
    policy = tool_policy or PlanExecuteAnswerPolicy(
        max_execute_before_answer=default_max_execute_before_answer(max_iteration)
    )
    worker_system = worker_system_message or DEFAULT_WORKER_SYSTEM_MESSAGE
    tools = [
        PlanTool(context).as_function_tool(),
        ExecuteTool(
            context=context,
            worker_model=worker_model,
            worker_model_url=model_url,
            worker_system_message=worker_system,
            task_tools=task_tools,
            worker_max_iteration=worker_max_iteration,
        ).as_function_tool(),
        AnswerTool(context).as_function_tool(),
    ]

    main_agent = PolicyChatAgent(
        system_message=system_message or DEFAULT_MAIN_SYSTEM_MESSAGE,
        model=main_model,
        tools=tools,
        max_iteration=max_iteration,
        tool_policy=policy,
        multi_context=context,
        step_timeout=600,
    )
    try:
        response = main_agent.step(build_task_state_prompt(question=task))
    except Exception as exc:
        partial_final_answer = ""
        if context.final_answer is not None:
            partial_final_answer = json.dumps(context.final_answer, ensure_ascii=False)
        setattr(
            exc,
            "partial_result",
            {
                "task": task,
                "model_url": model_url,
                "system_message": system_message,
                "final_answer": partial_final_answer,
                "terminated": None,
                "info": {},
                "messages": main_agent.chat_history,
                "subagent_messages": collect_subagent_messages(context.trace),
                "multi_agent_trace": context.trace,
                "tool_history": context.tool_history,
                "available_tools_by_round": context.available_tools_by_round,
                "plan_items": context.plan_items,
                "recorded_final_answer": context.final_answer,
            },
        )
        raise
    messages = main_agent.chat_history
    response_answer = response.msgs[-1].content if response.msgs else ""
    final_answer = response_answer
    if context.final_answer is not None:
        final_answer = json.dumps(context.final_answer, ensure_ascii=False)

    return {
        "task": task,
        "model_url": model_url,
        "system_message": system_message,
        "final_answer": final_answer,
        "terminated": response.terminated,
        "info": response.info,
        "messages": messages,
        "subagent_messages": collect_subagent_messages(context.trace),
        "multi_agent_trace": context.trace,
        "tool_history": context.tool_history,
        "available_tools_by_round": context.available_tools_by_round,
        "plan_items": context.plan_items,
        "recorded_final_answer": context.final_answer,
    }


def collect_subagent_messages(
    trace: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collect each worker conversation and the subtask that produced it."""
    subagent_messages = []
    for entry in trace:
        if entry.get("tool") != "execute" or "worker_messages" not in entry:
            continue

        kwargs = entry.get("kwargs", {})
        args = entry.get("args", [])
        subtask = kwargs.get("subtask") if isinstance(kwargs, dict) else None
        if subtask is None and isinstance(args, list) and args:
            subtask = args[0]

        subagent_messages.append(
            {
                "subtask": "" if subtask is None else str(subtask),
                "messages": entry.get("worker_messages", []),
            }
        )
    return subagent_messages


def build_task_state_prompt(
    question: str = None,
) -> str:
    """Build task state prompt for main agent."""

    lines = [
        "Decide the next action based on current progress.",
        "",
        f"Question: {question}",
        "",
    ]

    lines.append(
        "Now, call the appropriate tool to proceed whenever possible. You may directly respond (not recommended) ONLY when you have gathered sufficient information to deterministically answer the question."
    )

    return "\n".join(lines)


def default_max_execute_before_answer(max_iteration: int | None) -> int:
    """Derive the default execute budget from main-agent iteration budget."""
    if max_iteration is None:
        return 2
    return max(1, max_iteration - 2)


def create_local_model(
    model_url: str,
    api_key: str,
    model_config_dict: dict[str, Any] | None = None,
) -> Any:
    return ModelFactory.create(
        model_platform=LOCAL_MODEL_PLATFORM,
        model_type=LOCAL_MODEL_TYPE,
        model_config_dict=copy.deepcopy(model_config_dict),
        url=model_url,
        api_key=api_key,
    )


__all__ = [
    "AnswerTool",
    "AbstractWorkflowTool",
    "DEFAULT_MAIN_SYSTEM_MESSAGE",
    "DEFAULT_WORKER_SYSTEM_MESSAGE",
    "ExecuteTool",
    "MultiAgentContext",
    "PlanExecuteAnswerPolicy",
    "PlanTool",
    "PolicyChatAgent",
    "ToolAvailabilityPolicy",
    "create_local_model",
    "default_max_execute_before_answer",
    "run_multi",
]
