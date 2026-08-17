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
"""Three-state plan/execute/answer workflow for CAMELHarness."""

from __future__ import annotations

from typing import Any

from camel.agents import ChatAgent

from camel_harness.harness.context import MultiAgentContext
from camel_harness.harness.multi import (
    DEFAULT_MAIN_SYSTEM_MESSAGE,
    DEFAULT_WORKER_SYSTEM_MESSAGE,
    create_local_model,
    build_task_state_prompt,
)
from camel_harness.harness.tool_policy import (
    PlanExecuteAnswerPolicy,
    ToolAvailabilityPolicy,
)
from camel_harness.harness.workflow_tool import (
    AnswerTool,
    ExecuteTool,
    PlanTool,
)


def _json_safe(value: Any) -> Any:
    """Convert common CAMEL metadata values into JSON-safe values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return _json_safe(value.model_dump())
        except Exception:
            pass
    if hasattr(value, "to_dict"):
        try:
            return _json_safe(value.to_dict())
        except Exception:
            pass
    return str(value)


def run_tool(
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
    max_rounds: int | None = None,
    worker_max_iteration: int | None = None,
    worker_system_message: str | None = None,
) -> dict[str, Any]:
    """Run a plan -> execute -> answer workflow.

    The main agent can only see the abstract workflow tools.  Concrete search
    tools are exposed to the worker created by ``execute``.  Tool availability
    is filtered after every tool result by ``PolicyChatAgent``.
    """
    if main_model is None:
        if model_url is None:
            raise ValueError("model_url is required when main_model is not provided")
        main_model = create_local_model(
            model_url=model_url,
            api_key=api_key,
            model_config_dict=main_model_config_dict,
        )
    if worker_model is None:
        if model_url is not None and worker_model_config_dict is not None:
            worker_model = create_local_model(
                model_url=model_url,
                api_key=api_key,
                model_config_dict=worker_model_config_dict,
            )
        else:
            worker_model = main_model

    context = MultiAgentContext(task=task)
    policy = tool_policy or PlanExecuteAnswerPolicy(
        max_execute_before_answer=_default_execute_budget(max_rounds)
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

    # Import locally to keep the lightweight single/multi imports usable even
    # when callers only need the basic harness.
    from camel_harness.harness.policy_agent import PolicyChatAgent

    main_agent = PolicyChatAgent(
        system_message=system_message or DEFAULT_MAIN_SYSTEM_MESSAGE,
        model=main_model,
        tools=tools,
        max_iteration=max_rounds,
        tool_policy=policy,
        multi_context=context,
        step_timeout=600,
    )

    try:
        response = main_agent.step(build_task_state_prompt(question=task))
    except Exception as exc:
        partial = _build_result(
            task=task,
            model_url=model_url,
            system_message=system_message or DEFAULT_MAIN_SYSTEM_MESSAGE,
            response=None,
            main_agent=main_agent,
            context=context,
        )
        setattr(exc, "partial_result", partial)
        raise

    return _build_result(
        task=task,
        model_url=model_url,
        system_message=system_message or DEFAULT_MAIN_SYSTEM_MESSAGE,
        response=response,
        main_agent=main_agent,
        context=context,
    )


def _build_result(
    task: str,
    model_url: str | None,
    system_message: str,
    response: Any | None,
    main_agent: ChatAgent,
    context: MultiAgentContext,
) -> dict[str, Any]:
    """Build the common result shape used by the three evaluators."""
    response_text = ""
    terminated = None
    info: Any = {}
    if response is not None:
        messages = getattr(response, "msgs", None) or []
        response_text = messages[-1].content if messages else ""
        terminated = getattr(response, "terminated", None)
        info = getattr(response, "info", {}) or {}

    final_answer = response_text
    if context.final_answer is not None:
        import json

        final_answer = json.dumps(context.final_answer, ensure_ascii=False)

    trace = _json_safe(context.trace)
    return {
        "task": task,
        "model_url": model_url,
        "system_message": system_message,
        "final_answer": final_answer,
        "terminated": terminated,
        "info": _json_safe(info),
        "messages": _json_safe(main_agent.chat_history),
        "subagent_messages": _collect_subagent_messages(trace),
        "multi_agent_trace": trace,
        "tool_history": list(context.tool_history),
        "available_tools_by_round": _json_safe(
            getattr(context, "available_tools_by_round", [])
        ),
        "plan_items": list(context.plan_items),
        "state_sequence": list(context.tool_history),
        "rounds": len(context.tool_history),
        "recorded_final_answer": _json_safe(context.final_answer),
    }


def _collect_subagent_messages(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract worker conversations from the workflow trace."""
    return [
        {
            "subtask": str(entry.get("kwargs", {}).get("subtask", "")),
            "messages": entry.get("worker_messages", []),
        }
        for entry in trace
        if entry.get("tool") == "execute" and "worker_messages" in entry
    ]


def _default_execute_budget(max_rounds: int | None) -> int:
    """Reserve one round for planning and one for answering."""
    if max_rounds is None:
        return 2
    return max(1, max_rounds - 2)


__all__ = ["run_tool"]
