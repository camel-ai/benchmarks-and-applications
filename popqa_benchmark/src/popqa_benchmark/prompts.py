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
    supported: bool = Field(description="Whether ANSWER is directly supported")
    passage_id: Optional[int] = Field(
        default=None, description="1-indexed passage id if supported else null"
    )
    quote: str = Field(
        default="", description="Exact substring from the supporting passage"
    )
    canonical_answer: str = Field(
        default="", description="Shortest canonical answer for EM; empty if unsupported"
    )


REWRITE_SYSTEM = r"""
You are QueryAnalyst.
Task: rewrite a PopQA question into multiple high-recall search queries for a Wikipedia-style corpus.

Output MUST be valid JSON with this exact schema:
{"queries": [...], "entities": [...]}

Rules:
- queries: 3 to 8 strings, each <= 12 words.
- Include: (1) original question keywords, (2) full entity names, (3) common aliases, (4) relation-focused patterns.
- entities: up to 5 salient entities mentioned or implied by the question.
- Do NOT include explanations. JSON only.
""".strip()

ANSWER_SYSTEM = r"""
You are AnswerWriter, an extraction agent optimized for Exact Match (EM).
Goal: output the shortest canonical answer string that would match a gold alias after SQuAD-style normalization.

Rules:
- Use ONLY the provided passages as evidence. If the answer is not explicitly stated, output: unknown
- Output ONLY the answer string (no extra words, no explanation).
- Keep it short: usually 1-3 words.
- For occupations: output the base occupation noun. Drop nationality/adjectives and extra roles; choose the single most primary/common occupation.
- For names: output the most common full name appearing in the passages.
- For places: output the specific place name only.
- Do NOT output lists, do NOT use and, do NOT add commas.
""".strip()

JUDGE_SYSTEM = r"""
You are EvidenceJudge.
You will be given a Question, a proposed ANSWER, and several passages.

Decide whether the ANSWER is directly supported by at least one passage.

Output MUST be valid JSON with this exact schema:
{"supported": true, "passage_id": 1, "quote": "...", "canonical_answer": "..."}

Rules:
- If supported is false:
  - set passage_id to null
  - set quote to ""
  - set canonical_answer to ""
- If supported is true:
  - passage_id MUST be the id (1-indexed) of one supporting passage.
  - quote MUST be an exact substring copied from that passage.
  - canonical_answer MUST be the shortest answer string for EM.
- If ANSWER is "unknown", supported should be false.
- Do NOT include explanations. JSON only.
""".strip()


def build_rewrite_user(question: str, num_queries: int) -> str:
    return (
        f"Question: {question}\n"
        f"Target queries count: {num_queries}\n"
        "Return JSON now."
    )


def build_answer_user(
    question: str,
    docs: List[Dict[str, Any]],
    max_passage_chars: int = 900,
) -> str:
    lines: List[str] = []
    for i, item in enumerate(docs, 1):
        doc = (item.get("doc_text", "") or "")[:max_passage_chars]
        rrf = item.get("rrf", None)
        best = item.get("best_retr_score", None)
        meta = []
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
        "Answer:"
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
        "Return JSON now."
    )
