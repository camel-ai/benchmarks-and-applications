import re
from typing import Any, Dict, List
from .utils import doc_to_key, doc_to_text

_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def fuse_rrf(
    doc_lists: List[List[Dict[str, Any]]],
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    agg: Dict[str, Dict[str, Any]] = {}
    for docs in doc_lists:
        for rank0, item in enumerate(docs):
            rank = rank0 + 1
            key = doc_to_key(item)
            inc = 1.0 / (rrf_k + rank)
            doc_obj = item.get("document")
            if key not in agg:
                agg[key] = {
                    "key": key,
                    "document": doc_obj,
                    "doc_text": doc_to_text(doc_obj),
                    "rrf": 0.0,
                    "best_retr_score": item.get("score"),
                }
            agg[key]["rrf"] += inc
            score = item.get("score")
            if score is not None:
                best = agg[key]["best_retr_score"]
                if best is None or score > best:
                    agg[key]["best_retr_score"] = score
    fused = list(agg.values())
    fused.sort(key=lambda x: x["rrf"], reverse=True)
    return fused


def _token_set(text: str) -> set[str]:
    return {t.lower() for t in _WORD_RE.findall(text or "") if len(t) >= 3}


def rerank_light(
    question: str,
    fused_docs: List[Dict[str, Any]],
    topn: int = 50,
    out_k: int = 8,
) -> List[Dict[str, Any]]:
    qset = _token_set(question)
    candidates = fused_docs[: int(topn)]
    for item in candidates:
        dset = _token_set(item.get("doc_text", ""))
        overlap = len(qset & dset) / max(1, len(qset))
        item["overlap"] = overlap
        item["rank_score"] = float(item.get("rrf", 0.0)) + 0.15 * overlap
    candidates.sort(key=lambda x: x["rank_score"], reverse=True)
    return candidates[: int(out_k)]
