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
"""Common dataclasses and lightweight protocols for RL experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from camel.environments.models import Action, Observation


@runtime_checkable
class AgentIO(Protocol):
    """Minimal contract any CAMEL RL agent should satisfy.

    Implementations are expected to be coroutine-friendly so they can be
    composed inside async self-play loops.
    """

    async def act(
        self,
        observation: Observation,
        context: Optional[Dict[str, Any]] = None,
    ) -> Action:
        """Produce an action given the current observation and optional context."""

    async def aclose(self) -> None:
        """Clean up agent-side resources if necessary."""


@dataclass
class ValueEstimate:
    """Stores a scalar evaluation plus optional natural-language rationale."""

    name: str
    score: float
    rationale: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SelfPlayStep:
    """Single interaction within an episode."""

    state_id: str
    player: str
    observation: Observation
    action: Optional[Action] = None
    value_estimates: Dict[str, ValueEstimate] = field(default_factory=dict)
    policy_notes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SelfPlayEpisode:
    """Complete self-play trajectory."""

    steps: List[SelfPlayStep] = field(default_factory=list)
    final_reward: Optional[float] = None
    episode_info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryRecord:
    """Few-shot memory item that can be spliced into prompts on demand."""

    key: str
    content: str
    score: float = 0.0
    tags: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the record for storage backends."""

        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "MemoryRecord":
        """Deserialize a record produced by :meth:`to_dict`."""

        return cls(
            key=payload["key"],
            content=payload["content"],
            score=float(payload.get("score", 0.0)),
            tags=payload.get("tags", {}) or {},
            metadata=payload.get("metadata", {}) or {},
        )
