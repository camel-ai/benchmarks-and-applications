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
"""Utility builders for RL-focused agents that rely on CAMEL configs."""

from __future__ import annotations

from typing import Optional, Type, TypeVar

from camel.agents import BaseAgent, ChatAgent, CriticAgent
from camel.configs import BaseConfig
from camel.models import ModelFactory
from camel.types import ModelPlatformType

AgentT = TypeVar("AgentT", bound=BaseAgent)


def _create_model(
    *,
    model_platform: ModelPlatformType,
    model_type: str,
    model_config: Optional[BaseConfig],
    **factory_kwargs,
):
    config_dict = model_config.as_dict() if model_config else None
    return ModelFactory.create(
        model_platform=model_platform,
        model_type=model_type,
        model_config_dict=config_dict,
        **factory_kwargs,
    )


def build_chat_agent(
    system_prompt: str,
    *,
    model_platform: ModelPlatformType,
    model_type: str,
    model_config: Optional[BaseConfig] = None,
    **factory_kwargs,
) -> ChatAgent:
    """Create a :class:`ChatAgent` with standardized model configuration."""

    agent_kwargs = factory_kwargs.pop("agent_kwargs", {})
    model = _create_model(
        model_platform=model_platform,
        model_type=model_type,
        model_config=model_config,
        **factory_kwargs,
    )
    return ChatAgent(system_message=system_prompt, model=model, **agent_kwargs)


def build_critic_agent(
    system_prompt: str,
    *,
    model_platform: ModelPlatformType,
    model_type: str,
    model_config: Optional[BaseConfig] = None,
    **factory_kwargs,
) -> CriticAgent:
    """Create a :class:`CriticAgent` backed by ModelFactory."""

    agent_kwargs = factory_kwargs.pop("agent_kwargs", {})
    model = _create_model(
        model_platform=model_platform,
        model_type=model_type,
        model_config=model_config,
        **factory_kwargs,
    )
    return CriticAgent(system_message=system_prompt, model=model, **agent_kwargs)


def build_agent(
    agent_cls: Type[AgentT],
    *,
    system_prompt: str,
    model_platform: ModelPlatformType,
    model_type: str,
    model_config: Optional[BaseConfig] = None,
    **factory_kwargs,
) -> AgentT:
    """Generic builder for agents compatible with the BaseAgent interface."""

    agent_kwargs = factory_kwargs.pop("agent_kwargs", {})
    model = _create_model(
        model_platform=model_platform,
        model_type=model_type,
        model_config=model_config,
        **factory_kwargs,
    )
    try:
        # Most CAMEL agents use the ChatAgent-style signature.
        return agent_cls(
            system_message=system_prompt,
            model=model,
            **agent_kwargs,
        )
    except TypeError:
        return agent_cls(
            system_prompt=system_prompt,
            model=model,
            **agent_kwargs,
        )
