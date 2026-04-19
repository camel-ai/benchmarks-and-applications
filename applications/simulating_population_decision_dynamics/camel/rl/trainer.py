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
"""Base trainer scaffolding for CAMEL RL workflows."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from camel.logger import get_logger

from .environment import EnvironmentAdapter
from .types import SelfPlayEpisode


class BaseRLTrainer(ABC):
    """Common orchestration logic for running multiple self-play episodes."""

    def __init__(
        self,
        env: EnvironmentAdapter,
        episodes: int = 1,
        *,
        logger_name: Optional[str] = None,
    ) -> None:
        self._env = env
        self._episodes = episodes
        name = logger_name or f"rl.{self.__class__.__name__.lower()}"
        self._logger = get_logger(name)

    @property
    def env(self) -> EnvironmentAdapter:
        return self._env

    async def run(self) -> List[SelfPlayEpisode]:
        """Execute the configured number of episodes and collect trajectories."""

        await self._env.setup()
        completed: List[SelfPlayEpisode] = []
        try:
            for idx in range(self._episodes):
                await self.before_episode(idx)
                episode = await self.run_episode(idx)
                await self.after_episode(idx, episode)
                completed.append(episode)
        finally:
            await self._env.close()
        return completed

    async def before_episode(self, episode_index: int) -> None:
        """Hook executed before each episode (no-op by default)."""

    async def after_episode(
        self,
        episode_index: int,
        episode: SelfPlayEpisode,
    ) -> None:
        """Hook executed after each episode (no-op by default)."""

    @abstractmethod
    async def run_episode(self, episode_index: int) -> SelfPlayEpisode:
        """Implement the interaction loop that produces a trajectory."""
