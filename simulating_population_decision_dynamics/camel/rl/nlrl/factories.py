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
"""Factory helpers for constructing NLRL-specific agents."""

from __future__ import annotations

from typing import Optional

from camel.agents import ChatAgent, CriticAgent
from camel.configs import VLLMConfig
from camel.rl.agents import build_chat_agent, build_critic_agent
from camel.rl.token_counter import NaiveTokenCounter
from camel.types import ModelPlatformType

DEFAULT_MODEL_NAME = "gpt-3.5-turbo"
DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_API_KEY = "vllm"

_TOKEN_COUNTER = NaiveTokenCounter()


def create_actor_agent(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    temperature: float = 1.0,
    message_window_size: Optional[int] = None,
) -> ChatAgent:
    system_prompt = (
        "You are a strategic decision-maker. Your task is to perform policy improvement by selecting the best action for 'X' based on a set of evaluations for possible moves.\n\n"
        "For each move, you will receive its Language Value Function (LVF) and a scalar value.\n\n"
        "Your process:\n"
        "1. Compare the LVFs of all candidate moves.\n"
        "2. Identify the move that offers the most sustainable advantage, creates the strongest threat, or best mitigates an opponent's threat.\n"
        "3. Provide a step-by-step reasoning process for your final choice.\n\n"
        "Output Format:\n"
        "<Reasoning>...your detailed comparison and justification...</Reasoning>\n"
        "<Action>[The number of the best move]</Action>"
    )

    agent_kwargs = {}
    if message_window_size is not None:
        agent_kwargs["message_window_size"] = message_window_size

    return build_chat_agent(
        system_prompt=system_prompt,
        model_platform=ModelPlatformType.VLLM,
        model_type=model_name,
        model_config=VLLMConfig(temperature=temperature),
        url=base_url,
        api_key=api_key,
        token_counter=_TOKEN_COUNTER,
        agent_kwargs=agent_kwargs,
    )


def create_critic_agent(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    temperature: float = 1.0,
    message_window_size: Optional[int] = None,
) -> CriticAgent:
    system_prompt = (
        "You are a master Tic-Tac-Toe analyst. Your role is to act as a Language Value Function (LVF).\n"
        "For a given board state, you must provide a structured evaluation of 'X's position.\n\n"
        "Output Format:\n"
        "<LVF>\n"
        "1. Key Insights: (e.g., 'Center controlled', 'Fork threat created at [positions]', 'Forced win in 2 moves', 'Opponent has immediate threat at [pos]').\n"
        "2. Opponent's Strongest Reply: (Briefly describe the opponent 'O's best counter-move).\n"
        "3. Sustainability & Win Rate: (A language-based judgment on the long-term advantage and winning chances, e.g., 'Highly sustainable advantage, high win probability', 'Temporary advantage, likely a draw', 'Defensive position, low win probability').\n"
        "</LVF>\n"
        "<Value>[-1.0 to +1.0 scalar value, where +1 is near-win, 0 is drawish, -1 is near-loss]</Value>"
    )

    agent_kwargs = {}
    if message_window_size is not None:
        agent_kwargs["message_window_size"] = message_window_size

    return build_critic_agent(
        system_prompt=system_prompt,
        model_platform=ModelPlatformType.VLLM,
        model_type=model_name,
        model_config=VLLMConfig(temperature=temperature),
        url=base_url,
        api_key=api_key,
        token_counter=_TOKEN_COUNTER,
        agent_kwargs=agent_kwargs,
    )


def create_mean_field_agent(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    temperature: float = 0.7,
) -> ChatAgent:
    system_prompt = (
        "You are the mean-field model. Input: past population states/actions. "
        "Output a compact population signal m_t that best predicts next-step actions, "
        "following the JSON schema:\n"
        "{'mean_field_text': str, 'signals': {'stance_support': float, ...}}"
    )

    return build_chat_agent(
        system_prompt=system_prompt,
        model_platform=ModelPlatformType.VLLM,
        model_type=model_name,
        model_config=VLLMConfig(temperature=temperature),
        url=base_url,
        api_key=api_key,
        token_counter=_TOKEN_COUNTER,
    )


def create_master_agent(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    base_url: str = DEFAULT_BASE_URL,
    api_key: str = DEFAULT_API_KEY,
    temperature: float = 1.0,
) -> ChatAgent:
    system_prompt = (
        "You are a master agent operating in a multi-agent environment. "
        "Your task is to make decisions based on the average behavior of other agents in the environment.\n\n"
        "You will receive observations about the environment and must choose actions that optimize your performance while considering the master effects.\n\n"
        "Output Format:\n"
        "<Action>[The action you choose]</Action>"
    )

    return build_chat_agent(
        system_prompt=system_prompt,
        model_platform=ModelPlatformType.VLLM,
        model_type=model_name,
        model_config=VLLMConfig(temperature=temperature),
        url=base_url,
        api_key=api_key,
        token_counter=_TOKEN_COUNTER,
    )


def create_nlrl_actor_agent(**kwargs) -> ChatAgent:
    return create_actor_agent(message_window_size=100, **kwargs)


def create_nlrl_critic_agent(
    *,
    temperature: float = 0.0,
    message_window_size: int = 0,
    **kwargs,
) -> CriticAgent:
    return create_critic_agent(
        temperature=temperature,
        message_window_size=message_window_size,
        **kwargs,
    )


def create_nlrl_evaluator_agent(
    *,
    temperature: float = 1.0,
    message_window_size: int = 100,
    **kwargs,
) -> CriticAgent:
    system_prompt = (
        "You are a post-hoc game analyst. You will be given a game state, the action taken from that state, and the final outcome of the game (Monte Carlo result).\n"
        "Your task is to re-evaluate the initial state in light of the final outcome.\n\n"
        "Analyze if the initial evaluation was too optimistic or pessimistic and explain why. Did it overlook a threat or a hidden opportunity?\n\n"
        "Output Format:\n"
        "<Value>[-1.0 to +1.0 updated scalar value based on the outcome]</Value>\n"
        "<PostHocLVF>\n"
        "1. Re-evaluation: (e.g., 'The initial assessment was too optimistic. It missed the fork threat at positions 3 and 7.').\n"
        "2. Causal Reasoning: (Explain how the opponent's moves exploited the oversight).\n"
        "3. Corrected Judgment: (Provide an updated language value judgment for the state).\n"
        "</PostHocLVF>"
    )

    agent = build_critic_agent(
        system_prompt=system_prompt,
        model_platform=ModelPlatformType.VLLM,
        model_type=kwargs.get("model_name", DEFAULT_MODEL_NAME),
        model_config=VLLMConfig(temperature=temperature),
        url=kwargs.get("base_url", DEFAULT_BASE_URL),
        api_key=kwargs.get("api_key", DEFAULT_API_KEY),
        token_counter=_TOKEN_COUNTER,
        agent_kwargs={"message_window_size": message_window_size},
    )
    return agent


__all__ = [
    "create_actor_agent",
    "create_critic_agent",
    "create_mean_field_agent",
    "create_master_agent",
    "create_nlrl_actor_agent",
    "create_nlrl_critic_agent",
    "create_nlrl_evaluator_agent",
]
