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
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class RewriteOutput(BaseModel):
    queries: List[str] = Field(
        description="3-8 high-recall search queries; each <= 12 words"
    )
    entities: List[str] = Field(description="0-5 salient entities mentioned or implied")


class AnswerOutput(BaseModel):
    answer: str = Field(
        description="Shortest canonical answer string for EM; or 'unknown'"
    )


class JudgeOutput(BaseModel):
    supported: bool = Field(
        description="Whether the answer is directly supported by at least one passage"
    )
    passage_id: Optional[int] = Field(
        default=None, description="1-indexed passage id if supported else null"
    )
    quote: str = Field(
        default="", description="Exact substring from the supporting passage"
    )


REWRITE_SYSTEM = (
    "You are QueryAnalyst. "
    "Rewrite a PopQA question into high-recall search queries for a Wikipedia-style corpus. "
    "Return data strictly following the provided schema."
)

ANSWER_SYSTEM = (
    "You are AnswerWriter, optimized for Exact Match. "
    "Use only the provided passages. "
    "If the answer is not explicitly stated, output unknown. "
    "Return data strictly following the provided schema."
)

JUDGE_SYSTEM = (
    "You are EvidenceJudge. "
    "Decide whether the proposed answer is directly supported by at least one passage. "
    "Return data strictly following the provided schema."
)


def build_rewrite_user(question: str, num_queries: int) -> str:
    return (
        f"Question: {question}\n"
        f"Target queries count: {num_queries}\n"
        "Generate high-recall queries."
    )


def build_answer_user(
    question: str,
    docs: List[Dict[str, Any]],
    max_passage_chars: int = 900,
) -> str:
    lines: List[str] = []
    for i, item in enumerate(docs, 1):
        doc = (item.get("doc_text", "") or "")[:max_passage_chars]
        rrf = item.get("rrf")
        best = item.get("best_retr_score")
        meta: List[str] = []
        if best is not None:
            meta.append(f"best_retr={best:.4f}")
        if rrf is not None:
            meta.append(f"rrf={rrf:.6f}")
        meta_str = (" | " + ", ".join(meta)) if meta else ""
        lines.append(f"[Passage {i}{meta_str}]\n{doc}")
    context = "\n\n".join(lines)
    return (
        "Use the provided passages to answer the question.\n\n"
        f"{context}\n\n"
        f"Question: {question}\n"
        "Return the answer."
    )


def build_judge_user(
    question: str,
    answer: str,
    docs: List[Dict[str, Any]],
    max_passage_chars: int = 900,
) -> str:
    lines: List[str] = []
    for i, item in enumerate(docs, 1):
        doc = (item.get("doc_text", "") or "")[:max_passage_chars]
        lines.append(f"[Passage {i}]\n{doc}")
    context = "\n\n".join(lines)
    return (
        f"Question: {question}\n"
        f"ANSWER: {answer}\n\n"
        f"{context}\n\n"
        "Judge support and return structured result."
    )
