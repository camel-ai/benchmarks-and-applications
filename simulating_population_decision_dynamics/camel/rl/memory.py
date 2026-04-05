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
"""Prompt memory utilities for in-context supervision."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import json

from camel.storages import BaseKeyValueStorage, InMemoryKeyValueStorage

from .types import MemoryRecord


class PromptMemoryStore:
    """State-keyed prompt memory backed by CAMEL storage abstractions."""

    def __init__(
        self,
        *,
        storage: Optional[BaseKeyValueStorage] = None,
        max_per_key: Optional[int] = None,
    ) -> None:
        self._storage = storage or InMemoryKeyValueStorage()
        self._max_per_key = max_per_key
        self._records: Dict[str, List[MemoryRecord]] = defaultdict(list)
        self._hydrate_from_storage()

    def _hydrate_from_storage(self) -> None:
        try:
            payloads = self._storage.load()
        except FileNotFoundError:
            payloads = []
        for payload in payloads:
            record = MemoryRecord.from_dict(payload)
            self._insert(record, persist=False)

    def _insert(self, record: MemoryRecord, *, persist: bool) -> None:
        bucket = self._records[record.key]
        if any(existing.content == record.content for existing in bucket):
            return
        bucket.append(record)
        bucket.sort(key=lambda r: r.score, reverse=True)
        if self._max_per_key is not None:
            del bucket[self._max_per_key :]
        if persist:
            self._storage.save([record.to_dict()])

    def add(self, record: MemoryRecord) -> None:
        """Add a record and persist it via the configured storage backend."""

        self._insert(record, persist=True)

    def extend(self, records: Iterable[MemoryRecord]) -> None:
        for record in records:
            self.add(record)

    def get(self, key: str, top_k: Optional[int] = None) -> List[MemoryRecord]:
        bucket = self._records.get(key, [])
        if top_k is None:
            return list(bucket)
        return list(bucket)[:top_k]

    def keys(self) -> List[str]:
        return list(self._records.keys())

    def iter(self) -> Iterator[MemoryRecord]:
        for bucket in self._records.values():
            for record in bucket:
                yield record

    def clear(self) -> None:
        self._records.clear()
        self._storage.clear()


class PromptMemoryLoader:
    """Helper to populate a prompt store from datasets or files."""

    def __init__(self, store: Optional[PromptMemoryStore] = None) -> None:
        self.store = store or PromptMemoryStore()

    def load_records(self, records: Iterable[MemoryRecord]) -> None:
        self.store.extend(records)

    def load_jsonl(
        self,
        path: str | Path,
        *,
        key_field: str = "key",
        content_field: str = "content",
        score_field: Optional[str] = "score",
    ) -> None:
        """Load memory records from a JSONL file with flexible field mapping."""

        file_path = Path(path)
        with file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                payload = json.loads(line)
                key = payload[key_field]
                content = payload[content_field]
                score = float(payload.get(score_field, 0.0)) if score_field else 0.0
                metadata = {
                    k: v
                    for k, v in payload.items()
                    if k not in {key_field, content_field, score_field}
                }
                record = MemoryRecord(
                    key=key, content=content, score=score, metadata=metadata
                )
                self.store.add(record)

    def dump_jsonl(self, path: str | Path) -> None:
        """Persist the current store to disk for reproducibility."""

        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("w", encoding="utf-8") as fh:
            for record in self.store.iter():
                fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
