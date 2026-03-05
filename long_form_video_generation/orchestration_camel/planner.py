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
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Set

from orchestration_camel.registry import CamelToolRegistry
from orchestration_camel.schema import WorkflowGraph, Node, Edge


def _sanitize_graph(graph: WorkflowGraph, registry: CamelToolRegistry) -> WorkflowGraph:
    """
    Drop nodes whose tool is unknown; drop duplicate ids; drop dangling edges.
    """
    valid_tools: Set[str] = set(registry.as_dict().keys())
    seen_ids: Set[str] = set()
    keep_nodes: List[Node] = []
    for n in graph.nodes:
        if n.tool not in valid_tools:
            continue
        if n.id in seen_ids:
            continue
        seen_ids.add(n.id)
        keep_nodes.append(n)
    keep_ids = {n.id for n in keep_nodes}

    keep_edges = [
        e for e in graph.edges if e.source in keep_ids and e.target in keep_ids
    ]
    metadata = dict(graph.metadata)
    if len(keep_nodes) != len(graph.nodes):
        metadata["pruned_unknown_tools"] = True
    if len(keep_edges) != len(graph.edges):
        metadata["pruned_invalid_edges"] = True
    return WorkflowGraph(nodes=keep_nodes, edges=keep_edges, metadata=metadata)


def _camel_role_play_plan(
    user_input: str,
    registry: CamelToolRegistry,
    *,
    max_scenes: int = 1,
    chat_turn_limit: int = 6,
) -> WorkflowGraph | None:
    """
    Optional CAMEL RolePlaying plan. Returns None on failure.
    """
    try:
        from camel_bridge import ensure_camel_on_path  # type: ignore

        ensure_camel_on_path()
        from camel.societies import RolePlaying  # type: ignore
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[Camel Planner] CAMEL import failed: {exc}")
        return None

    tools_json = registry.to_json()
    system_msg = (
        "You are a workflow planner for video generation. "
        "Given user input and available tools (with their input/output schemas), "
        "produce a workflow graph JSON with fields: nodes, edges, metadata. "
        "Each node: {id, tool, inputs, outputs, params, retries}. "
        "Each edge: {source, target}. "
        f"Honor max_scenes={max_scenes}. Return ONLY JSON (no prose). "
        "Tool names must be chosen from the provided registry; do NOT invent new tools. "
        "Use 'inputs.*' to reference initial inputs; use 'nodeid.output_key' for dependencies."
    )
    user_msg = (
        f"User request:\n{user_input}\n\n"
        f"Available tools (JSON):\n{tools_json}\n\n"
        "You must output a JSON object with keys: nodes, edges, metadata. "
        "For inputs that depend on prior nodes, express as 'nodeid.output_key'."
        "\n\nExample:\n"
        "{\n"
        '  "nodes": [\n'
        '    {"id": "story", "tool": "StorySocietyTool", "inputs": {"idea": "inputs.idea", "user_requirement": "inputs.user_requirement", "style": "inputs.style", "working_dir": "inputs.working_dir"}, "outputs": ["story_path"]},\n'
        '    {"id": "script", "tool": "ScriptWriterTool", "inputs": {"story_path": "story.story_path", "user_requirement": "inputs.user_requirement", "style": "inputs.style", "working_dir": "inputs.working_dir"}, "outputs": ["script_path"]},\n'
        '    {"id": "characters", "tool": "CharacterSocietyTool", "inputs": {"story_path": "story.story_path", "working_dir": "inputs.working_dir"}, "outputs": ["characters_path"]},\n'
        '    {"id": "storyboard", "tool": "StoryboardSocietyTool", "inputs": {"script_path": "script.script_path", "characters_path": "characters.characters_path", "user_requirement": "inputs.user_requirement", "working_dir": "inputs.working_dir", "max_scenes": 1}, "outputs": ["storyboard_path", "shots_path"]},\n'
        '    {"id": "references", "tool": "ReferenceSocietyTool", "inputs": {"shots_path": "storyboard.shots_path", "working_dir": "inputs.working_dir"}, "outputs": ["reference_prompts"]},\n'
        '    {"id": "images", "tool": "CamelImageGeneratorTool", "inputs": {"shots_path": "storyboard.shots_path", "references": "references.reference_prompts", "working_dir": "inputs.working_dir"}, "outputs": ["keyframe_paths"]},\n'
        '    {"id": "videos", "tool": "CamelVertexVideoGeneratorTool", "inputs": {"shots_path": "storyboard.shots_path", "references": "references.reference_prompts", "working_dir": "inputs.working_dir"}, "outputs": ["video_paths"]}\n'
        "  ],\n"
        '  "edges": [\n'
        '    {"source": "story", "target": "script"},\n'
        '    {"source": "story", "target": "characters"},\n'
        '    {"source": "script", "target": "storyboard"},\n'
        '    {"source": "characters", "target": "storyboard"},\n'
        '    {"source": "storyboard", "target": "references"},\n'
        '    {"source": "references", "target": "images"},\n'
        '    {"source": "references", "target": "videos"}\n'
        "  ],\n"
        '  "metadata": {"planner": "camel_roleplaying"}\n'
        "}\n"
    )

    try:
        rp = RolePlaying(
            assistant_role_name="Planner",
            user_role_name="Requester",
            assistant_agent_kwargs={},
            user_agent_kwargs={},
            task_prompt=f"{system_msg}\n\n{user_msg}",
            with_task_specify=False,
        )
    except TypeError as exc:
        print(f"[Camel Planner] Failed to init CAMEL RolePlaying: {exc}")
        return None

    try:
        msg = rp.init_chat("Provide the workflow JSON now.")
        transcript: List[str] = []
        for _ in range(max(1, chat_turn_limit)):
            try:
                assistant_response, user_response = rp.step(msg)
            except ValueError as exc:
                # CAMEL internal reduction failed (no messages). Stop gracefully.
                print(f"[Camel Planner] RolePlaying step produced no messages: {exc}")
                break
            except Exception as exc:
                print(f"[Camel Planner] RolePlaying step failed: {exc}")
                break
            # If no messages produced, break to avoid ValueError
            if not assistant_response.msgs:
                break
            transcript.append(assistant_response.msgs[0].content.strip())
            msg = assistant_response.msgs[0]
            if assistant_response.terminated or user_response.terminated:
                break
    except Exception as exc:
        print(f"[Camel Planner] RolePlaying run failed: {exc}")
        return None

    for candidate in reversed(transcript):
        try:
            data = json.loads(candidate)
            nodes = [Node(**n) for n in data.get("nodes", [])]
            edges = [Edge(**e) for e in data.get("edges", [])]
            metadata = data.get("metadata", {})
            return WorkflowGraph(nodes=nodes, edges=edges, metadata=metadata)
        except Exception:
            continue

    print("[Camel Planner] Failed to parse JSON from CAMEL conversation.")
    return None


def plan_workflow_from_user_input(
    user_input: str,
    *,
    max_scenes: int = 1,
    registry: CamelToolRegistry | None = None,
    chat_turn_limit: int = 6,
    prefer_bench: bool = False,
    bench_path: str | None = None,
) -> WorkflowGraph:
    """
    CAMEL planner: try RolePlaying to emit a graph; fallback to fixed minimal DAG.
    """
    reg = registry or CamelToolRegistry()
    reg.auto_register()

    graph = _camel_role_play_plan(
        user_input,
        reg,
        max_scenes=max_scenes,
        chat_turn_limit=chat_turn_limit,
    )
    if graph:
        graph.metadata.setdefault("planner", "camel_roleplaying")
        graph.metadata.setdefault("max_scenes", max_scenes)
        graph = _sanitize_graph(graph, reg)
        if not graph.nodes:  # if all nodes pruned, fallback
            print(
                "[Camel Planner] All nodes pruned due to unknown tools; using stub DAG."
            )
        else:
            if graph.metadata.get("pruned_unknown_tools"):
                print(
                    "[Camel Planner] Pruned unknown tools from CAMEL output; using remaining nodes."
                )
            return graph

    # Bench-first fallback if requested
    if prefer_bench or bench_path:
        bench_input = bench_path or "inputs.bench_path"
        nodes = [
            Node(
                id="bench",
                tool="BenchLoaderTool",
                inputs={
                    "bench_path": bench_input,
                    "working_dir": "inputs.working_dir",
                    "max_shots": max_scenes,
                },
                outputs=[
                    "storyboard_path",
                    "shots_path",
                    "characters_path",
                    "script_path",
                ],
            ),
            Node(
                id="references",
                tool="ReferenceSocietyTool",
                inputs={
                    "shots_path": "bench.shots_path",
                    "working_dir": "inputs.working_dir",
                },
                outputs=["reference_prompts"],
            ),
            Node(
                id="images",
                tool="CamelImageGeneratorTool",
                inputs={
                    "shots_path": "bench.shots_path",
                    "references": "references.reference_prompts",
                    "working_dir": "inputs.working_dir",
                },
                outputs=["keyframe_paths"],
                params={"model": "dall-e-3"},
            ),
            Node(
                id="videos",
                tool="CamelVertexVideoGeneratorTool",
                inputs={
                    "shots_path": "bench.shots_path",
                    "references": "references.reference_prompts",
                    "working_dir": "inputs.working_dir",
                },
                outputs=["video_paths"],
                params={"duration": 5},
            ),
        ]
        edges = [
            Edge(source="bench", target="references"),
            Edge(source="references", target="images"),
            Edge(source="references", target="videos"),
        ]
        return WorkflowGraph(
            nodes=nodes,
            edges=edges,
            metadata={"planner": "bench_fallback", "max_scenes": max_scenes},
        )

    # Fallback minimal DAG
    nodes = [
        Node(
            id="story",
            tool="StorySocietyTool",
            inputs={
                "idea": "inputs.idea",
                "user_requirement": "inputs.user_requirement",
                "style": "inputs.style",
                "working_dir": "inputs.working_dir",
            },
            outputs=["story_path"],
        ),
        Node(
            id="script",
            tool="ScriptWriterTool",
            inputs={
                "story_path": "story.story_path",
                "user_requirement": "inputs.user_requirement",
                "style": "inputs.style",
                "working_dir": "inputs.working_dir",
            },
            outputs=["script_path"],
        ),
        Node(
            id="characters",
            tool="CharacterSocietyTool",
            inputs={
                "story_path": "story.story_path",
                "working_dir": "inputs.working_dir",
            },
            outputs=["characters_path"],
        ),
        Node(
            id="storyboard",
            tool="StoryboardSocietyTool",
            inputs={
                "script_path": "script.script_path",
                "characters_path": "characters.characters_path",
                "user_requirement": "inputs.user_requirement",
                "working_dir": "inputs.working_dir",
                "max_scenes": max_scenes,
            },
            outputs=["storyboard_path", "shots_path"],
        ),
        Node(
            id="references",
            tool="ReferenceSocietyTool",
            inputs={
                "shots_path": "storyboard.shots_path",
                "working_dir": "inputs.working_dir",
            },
            outputs=["reference_prompts"],
        ),
        Node(
            id="images",
            tool="CamelImageGeneratorTool",
            inputs={
                "shots_path": "storyboard.shots_path",
                "references": "references.reference_prompts",
                "working_dir": "inputs.working_dir",
            },
            outputs=["keyframe_paths"],
        ),
        Node(
            id="videos",
            tool="CamelVertexVideoGeneratorTool",
            inputs={
                "shots_path": "storyboard.shots_path",
                "references": "references.reference_prompts",
                "working_dir": "inputs.working_dir",
            },
            outputs=["video_paths"],
        ),
    ]
    edges = [
        Edge(source="story", target="characters"),
        Edge(source="story", target="storyboard"),
        Edge(source="characters", target="storyboard"),
        Edge(source="storyboard", target="references"),
        Edge(source="references", target="images"),
        Edge(source="references", target="videos"),
    ]
    return WorkflowGraph(
        nodes=nodes,
        edges=edges,
        metadata={
            "planner": "camel_stub",
            "max_scenes": max_scenes,
            "tools": reg.as_dict(),
            "fallback": True,
        },
    )


def save_stub_workflow(user_input: str, output_path: Path, max_scenes: int = 1) -> None:
    graph = plan_workflow_from_user_input(user_input=user_input, max_scenes=max_scenes)
    graph.save(output_path)
    payload: Dict[str, Any] = {
        "note": "Graph produced by CAMEL planner (roleplaying + stub fallback).",
        "user_input": user_input,
        "planner": graph.metadata.get("planner"),
    }
    output_path.with_suffix(".meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
