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
"""Tool availability policies for the multi-agent main agent."""

from __future__ import annotations

from camel_harness.harness.context import MultiAgentContext


class ToolAvailabilityPolicy:
    """Policy that decides which abstract tools are visible next."""

    def allowed_tools(self, context: MultiAgentContext) -> tuple[str, ...]:
        raise NotImplementedError


class PlanExecuteAnswerPolicy(ToolAvailabilityPolicy):
    """Default history-based plan/execute/answer policy."""

    def __init__(self, max_execute_before_answer: int = 2) -> None:
        self.max_execute_before_answer = max(1, max_execute_before_answer)

    def allowed_tools(self, context: MultiAgentContext) -> tuple[str, ...]:
        history = context.tool_history
        execute_count = history.count("execute")

        if not history:
            return ("plan",)
        if history[-1] == "plan":
            return ("execute",)
        if history[-1] == "execute" and execute_count < self.max_execute_before_answer:
            return ("execute", "answer")
        if history[-1] == "execute":
            return ("answer",)
        if history[-1] == "answer":
            return ()
        return ("plan",)
