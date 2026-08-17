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
"""Policy-aware CAMEL agent for internal tool-schema filtering."""

from __future__ import annotations

from typing import Any

from camel.agents import ChatAgent

from camel_harness.harness.context import MultiAgentContext
from camel_harness.harness.tool_policy import ToolAvailabilityPolicy


class PolicyChatAgent(ChatAgent):
    """ChatAgent that filters tool schemas from history before each iteration."""

    def __init__(
        self,
        *args: Any,
        tool_policy: ToolAvailabilityPolicy,
        multi_context: MultiAgentContext,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.tool_policy = tool_policy
        self.multi_context = multi_context
        self._active_iteration = 0

    def _get_model_response(
        self,
        openai_messages: list[Any],
        current_iteration: int = 0,
        response_format: Any | None = None,
        tool_schemas: list[dict[str, Any]] | None = None,
        prev_num_openai_messages: int = 0,
    ) -> Any:
        self._active_iteration = current_iteration
        allowed = set(self.tool_policy.allowed_tools(self.multi_context))
        filtered_schemas = [
            schema
            for schema in (tool_schemas or [])
            if schema.get("function", {}).get("name") in allowed
        ]
        self.multi_context.available_tools_by_round.append(
            {
                "round": current_iteration,
                "history": list(self.multi_context.tool_history),
                "tools": sorted(allowed),
            }
        )
        return super()._get_model_response(
            openai_messages=openai_messages,
            current_iteration=current_iteration,
            response_format=response_format,
            tool_schemas=filtered_schemas,
            prev_num_openai_messages=prev_num_openai_messages,
        )

    def _execute_tool(self, tool_call_request: Any) -> Any:
        allowed = set(self.tool_policy.allowed_tools(self.multi_context))
        if tool_call_request.tool_name not in allowed:
            raise ValueError(
                f"Tool {tool_call_request.tool_name!r} is not available after "
                f"history {self.multi_context.tool_history!r}"
            )
        return super()._execute_tool(tool_call_request)
