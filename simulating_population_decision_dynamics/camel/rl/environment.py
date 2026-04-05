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
"""Adapters that wrap CAMEL environments for RL pipelines."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Optional, Protocol, runtime_checkable

from camel.environments import Environment
from camel.environments.models import Action, Observation, StepResult


@runtime_checkable
class EnvironmentAdapter(Protocol):
    """Minimal async interface used by RL trainers."""

    async def setup(self) -> None:
        """Prepare environment resources (no-op by default)."""

    async def reset(self) -> Observation:
        """Reset the environment and return the initial observation."""

    async def step(self, action: Action) -> StepResult:
        """Apply an action and return step feedback."""

    async def close(self) -> None:
        """Release environment resources."""

    def raw(self) -> Environment:
        """Return the underlying environment implementation."""


class CamelEnvironmentAdapter(EnvironmentAdapter):
    """Wraps a CAMEL :class:`Environment` instance or factory."""

    def __init__(
        self,
        env_factory: Callable[[], Environment] | Environment,
    ) -> None:
        if callable(env_factory):
            self._factory: Callable[[], Environment] = env_factory  # type: ignore[assignment]
            self._env: Optional[Environment] = None
        else:
            self._factory = lambda: env_factory
            self._env = env_factory

    @property
    def env(self) -> Environment:
        if self._env is None:
            self._env = self._factory()
        return self._env

    async def setup(self) -> None:
        env = self.env
        setup_fn: Optional[Callable[[], Awaitable[None]]] = getattr(env, "setup", None)
        if setup_fn:
            await setup_fn()

    async def reset(self) -> Observation:
        return await self.env.reset()

    async def step(self, action: Action) -> StepResult:
        return await self.env.step(action)

    async def close(self) -> None:
        if self._env is None:
            return
        close_fn: Optional[Callable[[], Awaitable[None]]] = getattr(
            self._env, "close", None
        )
        if close_fn:
            await close_fn()
        self._env = None

    def raw(self) -> Environment:
        return self.env

    def render(self, *args: Any, **kwargs: Any) -> Optional[str]:
        render_fn = getattr(self.env, "render", None)
        if callable(render_fn):
            return render_fn(*args, **kwargs)
        return None
