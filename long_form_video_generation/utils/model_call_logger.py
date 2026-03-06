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
import json
import os
import time
import uuid
from typing import Any, Dict, Optional


class ModelCallLogger:
    """
    Lightweight JSONL logger that records when expensive model/tool calls start,
    finish, or are skipped because of cache / CAMEL data.
    """

    def __init__(self, log_path: str):
        self.log_path = log_path
        log_dir = os.path.dirname(log_path)
        os.makedirs(log_dir or ".", exist_ok=True)

    def _write(self, payload: Dict[str, Any]) -> None:
        payload.setdefault("timestamp", time.time())
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def start(
        self,
        stage: str,
        *,
        model: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        call_id = str(uuid.uuid4())
        self._write(
            {
                "call_id": call_id,
                "stage": stage,
                "model": model,
                "status": "started",
                "metadata": metadata or {},
            }
        )
        return call_id

    def end(
        self,
        call_id: str,
        *,
        status: str = "completed",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._write(
            {
                "call_id": call_id,
                "status": status,
                "metadata": metadata or {},
            }
        )

    def cached(
        self,
        stage: str,
        *,
        model: Optional[str] = None,
        reason: str = "cache_hit",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        extra = metadata.copy() if metadata else {}
        extra["reason"] = reason
        self._write(
            {
                "call_id": None,
                "stage": stage,
                "model": model,
                "status": "cached",
                "metadata": extra,
            }
        )

    def camel_bypass(
        self, stage: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        self._write(
            {
                "call_id": None,
                "stage": stage,
                "model": "CAMEL",
                "status": "camel_structured",
                "metadata": metadata or {},
            }
        )
