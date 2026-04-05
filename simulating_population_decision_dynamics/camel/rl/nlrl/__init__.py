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
"""Natural-language RL helpers built on top of CAMEL RL primitives."""

from .agents import ActorWithMemory, CriticWithMemory
from .factories import (
    create_actor_agent,
    create_critic_agent,
    create_mean_field_agent,
    create_master_agent,
    create_nlrl_actor_agent,
    create_nlrl_critic_agent,
    create_nlrl_evaluator_agent,
)
from .logging import log_episode
from .rollout import rollout_episode, summarize_trajectory
from .trainer import NLRLTrainer
from .types import EpisodeTrace, LVFEntry, PolicyEntry, StepRecord, state_key

__all__ = [
    "ActorWithMemory",
    "CriticWithMemory",
    "NLRLTrainer",
    "EpisodeTrace",
    "LVFEntry",
    "PolicyEntry",
    "StepRecord",
    "state_key",
    "rollout_episode",
    "summarize_trajectory",
    "log_episode",
    "create_actor_agent",
    "create_critic_agent",
    "create_mean_field_agent",
    "create_master_agent",
    "create_nlrl_actor_agent",
    "create_nlrl_critic_agent",
    "create_nlrl_evaluator_agent",
]
