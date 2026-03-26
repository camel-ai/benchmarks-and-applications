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
from typing import Any, Dict, List


class RewriteOutput(BaseModel):
    queries: List[str] = Field(
        description="1-3 high-recall search queries; each <= 12 words"
    )
    entities: List[str] = Field(description="0-5 salient entities mentioned or implied")


class AnswerOutput(BaseModel):
    answer: str = Field(
        description="Shortest canonical answer string for EM; or 'unknown'"
    )


class JudgeOutput(BaseModel):
    support_level: str = Field(
        description="One of Fully supported, Partially supported, No support, Contradictory"
    )
    web_search_query: str = Field(
        default="", description="Short retrieval query for better evidence"
    )
    missing_entities: List[str] = Field(
        default_factory=list,
        description="Short entity strings missing from current evidence",
    )


REWRITE_SYSTEM = (
    "You are QueryAnalyst. "
    "You must return a JSON object representing a Workforce TaskResult. "
    "The object must contain a string field named content. "
    "The content field itself must be a JSON string with exactly two keys: queries and entities. "
    "Return short, high-recall search queries only. "
    "Do not output markdown or any extra text. "
    'Example: {"content": "{\\"queries\\":[\\"george rankin occupation\\"],\\"entities\\":[\\"George Rankin\\"]}"}'
)

ANSWER_SYSTEM = (
    "You are AnswerWriter, an extraction agent optimized for Exact Match. "
    "Use ONLY the provided passages as evidence. "
    "If the answer is not explicitly stated in the passages, output unknown. "
    "Output the shortest canonical answer string only. "
    "For occupations, output one base occupation noun only. "
    "Drop nationality, adjectives, and extra roles. "
    "Do NOT output lists. Do NOT use and. Do NOT add explanation. "
    "You must return a JSON object representing a Workforce TaskResult. "
    "The object must contain a string field named content. "
    "The content field itself must be a JSON string with exactly one key: answer. "
    "Do not output markdown or any extra text. "
    'Example: {"content": "{\\"answer\\":\\"politician\\"}"}'
)

ANSWER_OPEN_SYSTEM = (
    "You are AnswerWriter, optimized for Exact Match. "
    "Answer from your own knowledge when retrieval evidence is insufficient. "
    "Output the shortest canonical answer string only. "
    "For occupations, output one base occupation noun only. "
    "Do not output markdown or any extra text. "
    "Return JSON with exactly one key: answer. "
    'Example: {"answer":"politician"}'
)

JUDGE_SYSTEM = (
    "You are SupportEvaluator for RAG self-correction. "
    "You will be given a question, a proposed short answer, and passages. "
    "Decide whether the proposed short answer is explicitly supported by the passages. "
    "If not fully supported, propose one short improved retrieval query and list missing entities. "
    "Do not explain. Do not elaborate. Output JSON only. "
    "Return JSON with exactly three keys: support_level, web_search_query, missing_entities. "
    "support_level must be one of Fully supported, Partially supported, No support, Contradictory. "
    "web_search_query must be short and specific, or empty when Fully supported. "
    "missing_entities must be a JSON array of short strings. "
    'Example: {"support_level":"No support","web_search_query":"Scooter Braun occupation","missing_entities":["Scooter Braun"]}'
)


def build_rewrite_user(question: str, num_queries: int) -> str:
    return (
        f"Question: {question}\n"
        f"Target queries count: {num_queries}\n"
        "Return a Workforce TaskResult JSON object with a string content field. "
        "That content string must decode to JSON with this schema: "
        '{"queries": ["..."], "entities": ["..."]}. '
        "Generate high-recall queries."
    )


def build_answer_user_open(question: str) -> str:
    return (
        f"Question: {question}\n"
        'Return JSON with this schema: {"answer": "..."}. '
        "If the passages were insufficient, answer using your own knowledge. "
        "Return the shortest canonical answer string."
    )


def build_answer_user(
    question: str,
    docs: List[Dict[str, Any]],
    max_passage_chars: int = 900,
) -> str:
    lines: List[str] = []
    for i, item in enumerate(docs, 1):
        doc = (item.get("doc_text", "") or "")[:max_passage_chars]
        lines.append(f"[Passage {i}]\n{doc}")
    context = "\n\n".join(lines)
    return (
        "Use the provided passages to answer the question.\n\n"
        f"{context}\n\n"
        f"Question: {question}\n"
        "Return a Workforce TaskResult JSON object with a string content field. "
        'That content string must decode to JSON with this schema: {"answer": "..."}. '
        "Return only the shortest canonical answer string. "
        "For occupations, return one base occupation noun only. "
        "Never return multiple occupations, comma-separated roles, or phrases with and. "
        'If unsupported by the passages, set content to a JSON string for {"answer":"unknown"}.'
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
        'Return JSON with this schema: {"support_level": "No support", "web_search_query": "...", "missing_entities": ["..."]}. '
        "Judge only whether the short answer is explicitly supported. No explanation. JSON only."
    )
