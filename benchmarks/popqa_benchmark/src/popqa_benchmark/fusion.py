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
        for rank0, d in enumerate(docs):
            rank = rank0 + 1
            key = doc_to_key(d)
            inc = 1.0 / (rrf_k + rank)

            doc_obj = d.get("document", None)
            doc_text = doc_to_text(doc_obj)

            if key not in agg:
                agg[key] = {
                    "key": key,
                    "document": doc_obj,
                    "doc_text": doc_text,
                    "rrf": 0.0,
                    "best_retr_score": d.get("score", None),
                }

            agg[key]["rrf"] += inc

            sc = d.get("score", None)
            if sc is not None:
                if (
                    agg[key]["best_retr_score"] is None
                    or sc > agg[key]["best_retr_score"]
                ):
                    agg[key]["best_retr_score"] = sc

    fused = list(agg.values())
    fused.sort(key=lambda x: x["rrf"], reverse=True)
    return fused


_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def _token_set(text: str) -> set:
    toks = [t.lower() for t in _WORD_RE.findall(text)]
    return {t for t in toks if len(t) >= 3}


def rerank_light(
    question: str,
    fused_docs: List[Dict[str, Any]],
    topn: int = 50,
    out_k: int = 8,
) -> List[Dict[str, Any]]:
    qset = _token_set(question)
    candidates = fused_docs[:topn]
    for d in candidates:
        dtext = d.get("doc_text", "")
        dset = _token_set(dtext)
        overlap = len(qset & dset) / max(1, len(qset))
        d["overlap"] = overlap
        d["rank_score"] = d["rrf"] + 0.15 * overlap

    candidates.sort(key=lambda x: x["rank_score"], reverse=True)
    return candidates[:out_k]
