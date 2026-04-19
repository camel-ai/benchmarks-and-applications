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
"""Memory helpers tailored for Natural-language RL workflows."""

from __future__ import annotations

from collections import defaultdict
from typing import DefaultDict, Iterator, List, Tuple
from loguru import logger

from .types import LVFEntry, PolicyEntry


class BaseMemory:
    def add(self, entry):  # pragma: no cover - interface remains for compatibility
        raise NotImplementedError

    def get(self, key: str, top_n: int = 6):  # pragma: no cover - interface remains
        raise NotImplementedError


class CriticMemory(BaseMemory):
    """In-memory store for language value function snippets."""

    def __init__(self) -> None:
        self._by_state: DefaultDict[str, List[LVFEntry]] = defaultdict(list)

    def add(self, entry: LVFEntry) -> None:
        logger.debug(f"Updated LVFEntry for key {entry.key}: {entry.lvf_text}...")
        self._by_state[entry.key] = [entry]

    def get(self, key: str, top_n: int = 6) -> List[LVFEntry]:
        return list(self._by_state.get(key, []))[:top_n]

    def items(self) -> Iterator[Tuple[str, List[LVFEntry]]]:
        """Iterate over all stored LVF entries grouped by key."""

        for key, entries in self._by_state.items():
            yield key, list(entries)


class ActorMemory(BaseMemory):
    """In-memory store for policy improvement traces."""

    def __init__(self) -> None:
        self._by_state: DefaultDict[str, List[PolicyEntry]] = defaultdict(list)

    def add(self, entry: PolicyEntry) -> None:
        logger.debug(
            f"Updated PolicyEntry for key {entry.key}: {entry.improved_reasoning}..."
        )
        self._by_state[entry.key] = [entry]

    def get(self, key: str, top_n: int = 6) -> List[PolicyEntry]:
        return list(self._by_state.get(key, []))[:top_n]

    def items(self) -> Iterator[Tuple[str, List[PolicyEntry]]]:
        """Iterate over all stored policy entries grouped by key."""

        for key, entries in self._by_state.items():
            yield key, list(entries)
