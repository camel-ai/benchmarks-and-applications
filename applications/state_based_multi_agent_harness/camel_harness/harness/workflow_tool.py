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
"""Abstract workflow tools for the multi-agent harness."""

from __future__ import annotations

from typing import Any

from camel.toolkits import FunctionTool

from camel_harness.harness.context import MultiAgentContext
from camel_harness.harness.single import run_single


class AbstractWorkflowTool:
    """Base class for tools exposed to the main orchestration agent."""

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def __init__(self, context: MultiAgentContext) -> None:
        self.context = context
        self.__name__ = self.name
        self.__doc__ = self.description

    def as_function_tool(self) -> FunctionTool:
        return FunctionTool(self, openai_tool_schema=self.openai_tool_schema())

    def openai_tool_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs.pop("strict", None)
        result = self.run(*args, **kwargs)
        self.record(args=args, kwargs=kwargs, result=result)
        self.context.tool_history.append(self.name)
        return result

    def run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError

    def record(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        self.context.trace.append(
            {
                "tool": self.name,
                "args": list(args),
                "kwargs": kwargs,
                "result": result,
            }
        )


class PlanTool(AbstractWorkflowTool):
    name = "plan"
    description = "Create or update a concise plan for solving the overall task."
    parameters = {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Concise ordered plan steps.",
            }
        },
        "required": ["steps"],
    }

    def run(self, steps: list[str]) -> dict[str, Any]:
        normalized = [str(step).strip() for step in steps if str(step).strip()]
        self.context.plan_items = normalized
        return {"plan": normalized}


class ExecuteTool(AbstractWorkflowTool):
    name = "execute"
    description = "Run a focused worker agent on one concrete subtask."
    parameters = {
        "type": "object",
        "properties": {
            "subtask": {
                "type": "string",
                "description": "A concrete subtask for the worker agent.",
            }
        },
        "required": ["subtask"],
    }

    def __init__(
        self,
        context: MultiAgentContext,
        worker_model: Any,
        worker_model_url: str | None,
        worker_system_message: str | None,
        task_tools: list[Any] | None,
        worker_max_iteration: int | None,
    ) -> None:
        super().__init__(context)
        self.worker_model = worker_model
        self.worker_model_url = worker_model_url
        self.worker_system_message = worker_system_message
        self.task_tools = task_tools or []
        self.worker_max_iteration = worker_max_iteration
        self._last_worker_result: dict[str, Any] | None = None

    def run(self, subtask: str) -> dict[str, Any]:
        result = run_single(
            task=subtask,
            model=self.worker_model,
            model_url=self.worker_model_url,
            system_message=self.worker_system_message,
            tools=self.task_tools,
            max_iteration=self.worker_max_iteration,
        )
        self._last_worker_result = result
        return {
            "findings": result["final_answer"],
        }

    def record(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        worker_result = self._last_worker_result or {}
        self.context.trace.append(
            {
                "tool": self.name,
                "args": list(args),
                "kwargs": kwargs,
                "result": result,
                "worker_final_answer": worker_result.get("final_answer", ""),
                "worker_messages": worker_result.get("messages", []),
                "worker_info": worker_result.get("info"),
            }
        )


class AnswerTool(AbstractWorkflowTool):
    name = "answer"
    description = "Record the final answer and brief justification."
    parameters = {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "The final answer span only.",
            },
            "justification": {
                "type": "string",
                "description": "One or two short sentences explaining the answer.",
            },
        },
        "required": ["answer", "justification"],
    }

    def run(self, answer: str, justification: str) -> dict[str, str]:
        final = {
            "justification": str(justification).strip(),
            "answer": str(answer).strip(),
        }
        self.context.final_answer = final
        return final
