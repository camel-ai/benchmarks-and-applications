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

import asyncio
from typing import Any, Dict, List, Optional

from orchestration_camel.registry import CamelToolRegistry
from orchestration_camel.schema import WorkflowGraph


class GraphExecutor:
    """
    Simple executor for CAMEL workflow graphs.
    Resolves inputs from initial_inputs or upstream node outputs,
    then runs tools in topological order.
    """

    def __init__(self, registry: CamelToolRegistry):
        self.registry = registry

    async def run(
        self,
        graph: WorkflowGraph,
        *,
        initial_inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        initial_inputs = initial_inputs or {}
        self.registry.auto_register()

        nodes = {n.id: n for n in graph.nodes}
        indegree: Dict[str, int] = {n.id: 0 for n in graph.nodes}
        adjacency: Dict[str, List[str]] = {n.id: [] for n in graph.nodes}
        for edge in graph.edges:
            if edge.source in nodes and edge.target in nodes:
                indegree[edge.target] += 1
                adjacency[edge.source].append(edge.target)

        ready = [node_id for node_id, deg in indegree.items() if deg == 0]
        results: Dict[str, Dict[str, Any]] = {}

        while ready:
            current_id = ready.pop(0)
            node = nodes[current_id]
            tool_cls = self.registry.get_tool_class(node.tool)
            tool = tool_cls()
            resolved_inputs = self._resolve_inputs(node.inputs, results, initial_inputs)

            attempt = 0
            last_err: Exception | None = None
            max_attempts = max(1, node.retries)
            while attempt < max_attempts:
                attempt += 1
                try:
                    outputs = await tool(**resolved_inputs)
                    results[current_id] = outputs
                    break
                except Exception as exc:
                    last_err = exc
                    print(
                        f"[Camel Executor] node '{current_id}' tool '{node.tool}' failed on attempt {attempt} with inputs {resolved_inputs}: {exc}"
                    )
                    if attempt >= max_attempts:
                        raise
                    await asyncio.sleep(0.5)
            else:
                if last_err:
                    raise last_err

            for tgt in adjacency[current_id]:
                indegree[tgt] -= 1
                if indegree[tgt] == 0:
                    ready.append(tgt)

        if len(results) != len(nodes):
            missing = set(nodes.keys()) - set(results.keys())
            raise RuntimeError(f"Graph execution incomplete; missing: {missing}")

        return results

    @staticmethod
    def _resolve_inputs(
        inputs: Dict[str, Any],
        context: Dict[str, Dict[str, Any]],
        initial: Dict[str, Any],
    ) -> Dict[str, Any]:
        resolved: Dict[str, Any] = {}
        for key, val in inputs.items():
            if isinstance(val, str):
                if val.startswith("inputs."):
                    # Default missing initial inputs to "" to avoid validation errors.
                    resolved[key] = initial.get(val.split(".", 1)[1], "")
                elif "." in val:
                    node_id, output_key = val.split(".", 1)
                    node_out = context.get(node_id, {})
                    if isinstance(node_out, dict):
                        resolved[key] = node_out.get(output_key, "")
                    else:
                        resolved[key] = ""
                else:
                    resolved[key] = val
            else:
                resolved[key] = val
        return resolved
