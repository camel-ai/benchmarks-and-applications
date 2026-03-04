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

from typing import Any, Dict
from pathlib import Path

from orchestration_camel.executor import GraphExecutor
from orchestration_camel.planner import plan_workflow_from_user_input
from orchestration_camel.registry import CamelToolRegistry


class CamelOrchestrator:
    """
    Combo planner + executor. Produces a workflow graph then executes it.
    """

    def __init__(self, registry: CamelToolRegistry | None = None):
        self.registry = registry or CamelToolRegistry()
        self.executor = GraphExecutor(self.registry)

    async def run(
        self,
        user_input: str,
        *,
        max_scenes: int = 1,
        initial_inputs: Dict[str, Any] | None = None,
        chat_turn_limit: int = 6,
        save_graph_path: str | Path | None = None,
        prefer_bench: bool = False,
        bench_path: str | None = None,
    ) -> Dict[str, Dict[str, Any]]:
        initial_inputs = initial_inputs or {}
        if bench_path and "bench_path" not in initial_inputs:
            initial_inputs["bench_path"] = bench_path
        graph = plan_workflow_from_user_input(
            user_input=user_input,
            max_scenes=max_scenes,
            registry=self.registry,
            chat_turn_limit=chat_turn_limit,
            prefer_bench=prefer_bench,
            bench_path=bench_path,
        )
        # If planner failed, return empty dict to allow caller fallback.
        if graph is None:
            return {}
        if save_graph_path:
            try:
                Path(save_graph_path).parent.mkdir(parents=True, exist_ok=True)
                graph.save(Path(save_graph_path))
            except Exception as exc:  # pragma: no cover - best-effort save
                print(f"[Camel Orchestrator] Failed to save workflow graph: {exc}")
        return await self.executor.run(graph, initial_inputs=initial_inputs)
