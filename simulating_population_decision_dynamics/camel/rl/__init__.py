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
"""Reinforcement learning utilities built on top of CAMEL.

This package gathers reusable abstractions for self-play, memory-backed
prompting, and evaluation loops so experiment code can live inside the
core CAMEL tree and share infrastructure with other modules.
"""

from .agents import build_agent, build_chat_agent, build_critic_agent
from .nlrl import NLRLTrainer
from .types import (
    AgentIO,
    MemoryRecord,
    SelfPlayEpisode,
    SelfPlayStep,
    ValueEstimate,
)
from .trainer import BaseRLTrainer
from .environment import EnvironmentAdapter, CamelEnvironmentAdapter
from .memory import PromptMemoryLoader, PromptMemoryStore
from .token_counter import NaiveTokenCounter

__all__ = [
    "build_agent",
    "build_chat_agent",
    "build_critic_agent",
    "AgentIO",
    "MemoryRecord",
    "SelfPlayEpisode",
    "SelfPlayStep",
    "ValueEstimate",
    "BaseRLTrainer",
    "EnvironmentAdapter",
    "CamelEnvironmentAdapter",
    "PromptMemoryStore",
    "PromptMemoryLoader",
    "NaiveTokenCounter",
    "NLRLTrainer",
]
