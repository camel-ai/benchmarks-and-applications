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

from typing import Any, Dict, List

from .utils import doc_to_key, doc_to_text


def fuse_rrf(
    doc_lists: List[List[Dict[str, Any]]], rrf_k: int = 60
) -> List[Dict[str, Any]]:
    agg: Dict[str, Dict[str, Any]] = {}
    for docs in doc_lists:
        for rank0, item in enumerate(docs):
            rank = rank0 + 1
            key = doc_to_key(item)
            inc = 1.0 / (rrf_k + rank)

            doc_obj = item.get("document")
            doc_text = doc_to_text(doc_obj)

            if key not in agg:
                agg[key] = {
                    "key": key,
                    "document": doc_obj,
                    "doc_text": doc_text,
                    "rrf": 0.0,
                    "best_retr_score": item.get("score"),
                }

            agg[key]["rrf"] += inc

            score = item.get("score")
            if score is not None:
                best_score = agg[key]["best_retr_score"]
                if best_score is None or score > best_score:
                    agg[key]["best_retr_score"] = score

    fused = list(agg.values())
    fused.sort(key=lambda value: value["rrf"], reverse=True)
    return fused


_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _token_set(text: str) -> set[str]:
    tokens = [token.lower() for token in _WORD_RE.findall(text or "")]
    return {token for token in tokens if len(token) >= 3}


def rerank_light(
    question: str,
    fused_docs: List[Dict[str, Any]],
    topn: int = 50,
    out_k: int = 8,
) -> List[Dict[str, Any]]:
    qset = _token_set(question)
    candidates = fused_docs[:topn]
    for item in candidates:
        doc_text = item.get("doc_text", "")
        dset = _token_set(doc_text)
        overlap = len(qset & dset) / max(1, len(qset))
        item["overlap"] = overlap
        item["rank_score"] = item["rrf"] + 0.15 * overlap

    candidates.sort(key=lambda value: value["rank_score"], reverse=True)
    return candidates[:out_k]


# def canonicalize_from_context(pred: str, docs: List[Dict[str, Any]]) -> str:
#     if not pred or pred.strip().lower() == "unknown":
#         return "unknown"
#     ctx = "\n".join([(d.get("doc_text", "") or "") for d in docs])
#     pat = re.escape(pred.strip()).replace(r"\ ", r"\s+")
#     m = re.search(pat, ctx, flags=re.IGNORECASE)
#     if m:
#         return ctx[m.start(): m.end()].strip()
#     return pred.strip()
