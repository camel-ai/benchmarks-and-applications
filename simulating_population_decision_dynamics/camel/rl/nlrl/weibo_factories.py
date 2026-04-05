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

from typing import Optional

from camel.agents import ChatAgent
from camel.configs import VLLMConfig
from camel.prompts.rl.weibo import (
    WEIBO_ACTOR_PROMPT,
    WEIBO_MEAN_FIELD_PROMPT,
)
from camel.rl.agents import build_chat_agent
from camel.rl.token_counter import NaiveTokenCounter
from camel.types import ModelPlatformType

DEFAULT_MODEL_NAME = "gpt-3.5-turbo"
DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_API_KEY = "vllm"

_TOKEN_COUNTER = NaiveTokenCounter()


def _build_weibo_agent(
    prompt: str,
    *,
    model_name: str,
    base_url: str,
    api_key: str,
    temperature: float,
    message_window_size: Optional[int],
) -> ChatAgent:
    agent_kwargs = {}
    if message_window_size is not None:
        agent_kwargs["message_window_size"] = message_window_size

    return build_chat_agent(
        system_prompt=prompt,
        model_platform=ModelPlatformType.VLLM,
        model_type=model_name,
        model_config=VLLMConfig(
            temperature=temperature,
            logprobs=True,
        ),
        url=base_url,
        api_key=api_key,
        token_counter=_TOKEN_COUNTER,
        agent_kwargs=agent_kwargs,
    )


def create_weibo_actor_agent(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    temperature: float = 0.7,
    message_window_size: Optional[int] = 256,
) -> ChatAgent:
    return _build_weibo_agent(
        WEIBO_ACTOR_PROMPT,
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        message_window_size=message_window_size,
    )


def create_weibo_mean_field_agent(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    temperature: float = 0.5,
    message_window_size: Optional[int] = 128,
) -> ChatAgent:
    return _build_weibo_agent(
        WEIBO_MEAN_FIELD_PROMPT,
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        message_window_size=message_window_size,
    )
