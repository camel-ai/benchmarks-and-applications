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
"""NLRL-specific type definitions living under the CAMEL RL package."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from camel.rl.types import SelfPlayEpisode


def state_key(board: List[str], player: str = "X") -> str:
    """Generate a stable identifier for a board + player combination."""

    return hashlib.md5(("".join(board) + "|" + player).encode()).hexdigest()


@dataclass
class LVFEntry:
    """Language value function snapshot stored inside critic memory."""

    key: str
    lvf_text: str
    value: float
    source: str
    meta: Dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


@dataclass
class PolicyEntry:
    """Policy improvement record captured after an actor decision."""

    key: str
    improved_reasoning: str
    action: int
    confidence: float
    meta: Dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


@dataclass
class StepRecord:
    """Detailed log for a single move inside an episode."""

    key: str
    board: List[str]
    player: str
    action: Optional[int] = None
    critic_value_map: Dict[int, float] = field(default_factory=dict)
    critic_lvf_map: Dict[int, str] = field(default_factory=dict)
    td_value_map: Dict[int, float] = field(default_factory=dict)
    td_lvf_map: Dict[int, str] = field(default_factory=dict)
    chosen_move: Optional[int] = None


@dataclass
class EpisodeTrace(SelfPlayEpisode):
    """Trajectory summary used across the NLRL pipelines."""

    steps: List[StepRecord] = field(default_factory=list)
    final_reward: float = 0.0
