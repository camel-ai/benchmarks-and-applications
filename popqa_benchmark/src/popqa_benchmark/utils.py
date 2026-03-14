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
        value = doc_obj.get("contents")
        return value.strip() if isinstance(value, str) else ""
    return str(doc_obj)


def doc_to_key(item: Dict[str, Any]) -> str:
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
