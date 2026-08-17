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
"""Single-agent harness built directly on CAMEL ChatAgent."""

from __future__ import annotations

from typing import Any

from camel.agents import ChatAgent
from camel.models import ModelFactory

LOCAL_MODEL_PLATFORM = "openai-compatible-model"
LOCAL_MODEL_TYPE = "local"


def run_single(
    task: str,
    model_url: str | None = None,
    system_message: str | None = None,
    api_key: str = "EMPTY",
    model: Any | None = None,
    model_config_dict: dict[str, Any] | None = None,
    tools: list[Any] | None = None,
    max_iteration: int | None = None,
) -> dict[str, Any]:
    """Run one CAMEL ChatAgent step and return metadata for this run."""
    if model is None:
        if model_url is None:
            raise ValueError("model_url is required when model is not provided")
        model = ModelFactory.create(
            model_platform=LOCAL_MODEL_PLATFORM,
            model_type=LOCAL_MODEL_TYPE,
            model_config_dict=model_config_dict,
            url=model_url,
            api_key=api_key,
        )

    agent = ChatAgent(
        system_message=system_message,
        model=model,
        tools=tools,
        max_iteration=max_iteration,
    )
    response = agent.step(task)
    messages = agent.chat_history

    return {
        "task": task,
        "model_url": model_url,
        "system_message": system_message,
        "final_answer": response.msgs[-1].content if response.msgs else "",
        "terminated": response.terminated,
        "info": response.info,
        "messages": messages,
    }
