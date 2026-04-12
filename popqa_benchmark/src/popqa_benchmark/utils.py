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
import hashlib
import json
import re
import string
from typing import Any, Dict, List


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_max_over_ground_truths(pred: str, gts: List[str]) -> int:
    p = normalize_answer(pred)
    return max(1 if p == normalize_answer(gt) else 0 for gt in gts)


def parse_possible_answers(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
        return [value]
    return [str(value)]


def doc_to_text(doc_obj: Any) -> str:
    if doc_obj is None:
        return ""
    if isinstance(doc_obj, str):
        return doc_obj

    if isinstance(doc_obj, dict):
        for k in ("contents", "text", "content", "document", "passage", "ctx"):
            v = doc_obj.get(k, None)
            if isinstance(v, str) and v.strip():
                return v

        title = doc_obj.get("title", "")
        body = doc_obj.get("body", "") or doc_obj.get("paragraph", "")
        if isinstance(title, str) or isinstance(body, str):
            s = (str(title) + "\n" + str(body)).strip()
            if s:
                return s

        return json.dumps(doc_obj, ensure_ascii=False, sort_keys=True)

    return str(doc_obj)


def doc_to_key(item: Dict[str, Any]) -> str:
    doc_obj = item.get("document", None)

    if "id" in item and item["id"] is not None:
        return str(item["id"])

    if isinstance(doc_obj, dict):
        pid = doc_obj.get("id", None)
        if pid is not None:
            return str(pid)

    txt = doc_to_text(doc_obj)
    return hashlib.md5(txt.encode("utf-8", errors="ignore")).hexdigest()
