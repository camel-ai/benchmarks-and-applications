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
import re
import json
import string
import hashlib

from typing import Any, Dict, List


def normalize_answer(text: str) -> str:
    value = (text or "").lower()
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    value = "".join(ch for ch in value if ch not in set(string.punctuation))
    return " ".join(value.split())


def em_max_over_ground_truths(pred: str, golds: List[str]) -> int:
    norm_pred = normalize_answer(pred)
    return 1 if any(norm_pred == normalize_answer(g) for g in (golds or [])) else 0


def doc_to_text(doc_obj: Any) -> str:
    if doc_obj is None:
        return ""
    if isinstance(doc_obj, str):
        return doc_obj
    if isinstance(doc_obj, dict):
        for key in ("contents", "text", "content", "document", "passage", "ctx"):
            value = doc_obj.get(key)
            if isinstance(value, str) and value.strip():
                return value
        title = doc_obj.get("title", "")
        body = doc_obj.get("body", "") or doc_obj.get("paragraph", "")
        if isinstance(title, str) or isinstance(body, str):
            merged = (str(title) + "\n" + str(body)).strip()
            if merged:
                return merged
        return json.dumps(doc_obj, ensure_ascii=False, sort_keys=True)
    return str(doc_obj)


def doc_to_key(item: Dict[str, Any]) -> str:
    if "id" in item and item["id"] is not None:
        return str(item["id"])
    doc = item.get("document")
    if isinstance(doc, dict) and doc.get("id") is not None:
        return str(doc["id"])
    text = doc_to_text(doc)
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()


def parse_possible_answers(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            return [value]
    return [str(value)]
