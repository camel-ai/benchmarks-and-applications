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
import re
from typing import Any, Dict, List, Optional, Tuple


REWRITE_SYSTEM = """
You generate search queries for question answering.
Given a question, produce a small set of concise search queries that help retrieve evidence for the exact entity and relation asked in the question.

Return the result using the following XML structure only:
<rewrite>
  <queries>
    <query>...</query>
  </queries>
  <entities>
    <entity>...</entity>
  </entities>
</rewrite>

Prefer queries that disambiguate short or ambiguous titles by adding likely media, person, work, place, or domain hints when appropriate.
Include the original entity name exactly as written in the question in at least one query.
Do not add explanations.
""".strip()


ANSWER_SYSTEM = """
You answer factual questions using the provided passages.
Return the answer inside <answer> and </answer> without any explanation.
For example: <answer>politician</answer>.
The answer must be the shortest standalone entity directly supported by the passages.
Return only one entity, never a sentence, list, or compound phrase.
Strip unnecessary modifiers.
If multiple roles or labels apply, return only the most central one.
If the passages do not clearly support an answer, still try your best guess based on the passages and return it inside <answer> tags.
""".strip()


FALLBACK_SYSTEM = """
You answer factual questions using your own knowledge.
Return the answer inside <answer> and </answer> without any explanation.
For example: <answer>politician</answer>.
The answer must be the shortest standalone entity.
Return only one entity, never a sentence, list, or compound phrase.
Strip unnecessary modifiers.
If multiple roles or labels apply, return only the most central one.
Always provide your best guess. Do not say you do not know.
""".strip()


JUDGE_SYSTEM = """
You verify whether a proposed answer is directly supported by the provided passages. Return only the following XML structure:
<verification>
  <supported>true|false</supported>
  <passage_id>1</passage_id>
  <quote>exact supporting text</quote>
  <canonical_answer>shortest standalone answer string</canonical_answer>
</verification>

If the answer is not directly supported, set supported to false, passage_id to null, quote to empty, and canonical_answer to empty.
If the answer is directly supported, canonical_answer must be the shortest standalone answer string supported by the passages, not a full sentence and not a compound list.
Prefer a short canonical label over a long descriptive phrase.
Do not add any explanation.
""".strip()


_TAG_RE_TEMPLATE = r"<{tag}\b[^>]*>(.*?)</{tag}>"
_BLOCK_RE_TEMPLATE = r"<{tag}\b[^>]*>.*?</{tag}>"
_JSON_RE = re.compile(r"(\{.*\}|\[.*\])", re.DOTALL)


def extract_tag_text(text: str, tag: str) -> Optional[str]:
    m = re.search(
        _TAG_RE_TEMPLATE.format(tag=re.escape(tag)),
        text,
        flags=re.I | re.S,
    )
    if not m:
        return None
    return m.group(1).strip()


def extract_all_tag_text(text: str, tag: str) -> List[str]:
    return [
        m.strip()
        for m in re.findall(
            _TAG_RE_TEMPLATE.format(tag=re.escape(tag)),
            text,
            flags=re.I | re.S,
        )
        if m and m.strip()
    ]


def extract_xml_block(text: str, tag: str) -> Optional[str]:
    m = re.search(
        _BLOCK_RE_TEMPLATE.format(tag=re.escape(tag)),
        text,
        flags=re.I | re.S,
    )
    if not m:
        return None
    return m.group(0).strip()


def extract_json_block(text: str) -> Optional[str]:
    m = _JSON_RE.search(text)
    if not m:
        return None
    return m.group(1)


def safe_parse_rewrite_output(text: str) -> Tuple[List[str], List[str]]:
    text = text.strip()

    block = extract_xml_block(text, "rewrite")
    if block is not None:
        queries = [q.strip() for q in extract_all_tag_text(block, "query") if q.strip()]
        entities = [
            e.strip() for e in extract_all_tag_text(block, "entity") if e.strip()
        ]
        if queries or entities:
            return queries, entities

    block = extract_json_block(text)
    if block is not None:
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                queries = [
                    str(x).strip()
                    for x in (obj.get("queries", []) or [])
                    if str(x).strip()
                ]
                entities = [
                    str(x).strip()
                    for x in (obj.get("entities", []) or [])
                    if str(x).strip()
                ]
                return queries, entities
            if isinstance(obj, list):
                return [str(x).strip() for x in obj if str(x).strip()], []
        except Exception:
            pass

    lines = [ln.strip(" \t-\u2022*") for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    cleaned = []
    for ln in lines:
        ln2 = re.sub(
            r"^(queries|query|entities|entity)\s*:\s*",
            "",
            ln,
            flags=re.I,
        ).strip()
        if ln2:
            cleaned.append(ln2)
    return cleaned[:6], []


def postprocess_answer(raw: str) -> str:
    raw = re.sub(r"\s+", " ", str(raw)).strip()
    raw = raw.strip(" \t\n\r.,;:!?\"'")

    if not raw:
        return ""

    low = raw.lower()
    for prefix in ("answer:", "the answer is", "it is", "it's"):
        if low.startswith(prefix):
            raw = raw[len(prefix) :].strip(" \t\n\r:,-")
            break

    raw = raw.strip(" \t\n\r.,;:!?\"'")

    if len(raw.split()) > 12:
        return ""

    return raw


def safe_parse_answer_output(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""

    raw = extract_tag_text(text, "answer")
    if raw is not None:
        result = postprocess_answer(raw)
        if result and result.lower() not in (
            "unknown",
            "i don't know",
            "not sure",
        ):
            return result

    partial = re.search(r"<answer>\s*(.*)", text, flags=re.I | re.S)
    if partial:
        raw = re.split(
            r"</answer>",
            partial.group(1),
            maxsplit=1,
            flags=re.I,
        )[0].strip()
        result = postprocess_answer(raw)
        if result and result.lower() not in (
            "unknown",
            "i don't know",
            "not sure",
        ):
            return result

    for ln in text.splitlines():
        ln = ln.strip()
        if ln:
            result = postprocess_answer(ln)
            if result and result.lower() not in (
                "unknown",
                "i don't know",
                "not sure",
            ):
                return result

    return ""


def safe_parse_judge_output(text: str) -> Dict[str, Any]:
    text = text.strip()

    block = extract_xml_block(text, "verification")
    if block is not None:
        supported_raw = extract_tag_text(block, "supported")
        passage_id_raw = extract_tag_text(block, "passage_id")
        quote = extract_tag_text(block, "quote") or ""
        canonical = extract_tag_text(block, "canonical_answer") or ""

        supported = (
            supported_raw is not None and supported_raw.strip().lower() == "true"
        )
        pid = None
        if passage_id_raw is not None:
            v = passage_id_raw.strip().lower()
            if v not in ("null", "", "none"):
                try:
                    pid = int(v)
                except Exception:
                    pid = None

        if not supported:
            return {
                "supported": False,
                "passage_id": None,
                "quote": "",
                "canonical_answer": "",
            }

        return {
            "supported": True,
            "passage_id": pid,
            "quote": quote.strip(),
            "canonical_answer": canonical.strip(),
        }

    block = extract_json_block(text)
    if block is not None:
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                supported = bool(obj.get("supported", False))
                passage_id = obj.get("passage_id", None)
                quote = str(obj.get("quote", "") or "").strip()
                canonical = str(obj.get("canonical_answer", "") or "").strip()

                if passage_id is None:
                    pid = None
                else:
                    try:
                        pid = int(passage_id)
                    except Exception:
                        pid = None

                if not supported:
                    return {
                        "supported": False,
                        "passage_id": None,
                        "quote": "",
                        "canonical_answer": "",
                    }

                return {
                    "supported": True,
                    "passage_id": pid,
                    "quote": quote,
                    "canonical_answer": canonical,
                }
        except Exception:
            pass

    return {
        "supported": False,
        "passage_id": None,
        "quote": "",
        "canonical_answer": "",
    }


def build_rewrite_prompt(
    question: str,
    num_queries: int = 3,
) -> Tuple[str, str]:
    user = (
        f"<question>{question}</question>\n"
        f"<target_queries>{num_queries}</target_queries>\n"
        "Return the rewrite result now."
    )
    return REWRITE_SYSTEM, user


def build_passages_block(
    docs: List[Dict[str, Any]],
    max_passage_chars: int = 900,
    include_meta: bool = False,
) -> str:
    parts: List[str] = ["<passages>"]
    for i, d in enumerate(docs, 1):
        doc = (d.get("doc_text", "") or "")[:max_passage_chars]
        attrs = [f'id="{i}"']
        if include_meta:
            best = d.get("best_retr_score", None)
            rrf = d.get("rrf", None)
            if best is not None:
                attrs.append(f'best_retr="{best:.4f}"')
            if rrf is not None:
                attrs.append(f'rrf="{rrf:.6f}"')
        parts.append(f"<passage {' '.join(attrs)}>\n{doc}\n</passage>")
    parts.append("</passages>")
    return "\n".join(parts)


def build_answer_prompt(
    question: str,
    docs: List[Dict[str, Any]],
    max_passage_chars: int = 900,
) -> Tuple[str, str]:
    user = (
        f"<question>{question}</question>\n"
        f"{build_passages_block(docs, max_passage_chars=max_passage_chars, include_meta=True)}\n"
        "Return the final answer now."
    )
    return ANSWER_SYSTEM, user


def build_fallback_prompt(question: str) -> Tuple[str, str]:
    user = f"<question>{question}</question>\n" "Return the answer now."
    return FALLBACK_SYSTEM, user


def build_judge_prompt(
    question: str,
    answer: str,
    docs: List[Dict[str, Any]],
    max_passage_chars: int = 900,
) -> Tuple[str, str]:
    user = (
        f"<question>{question}</question>\n"
        f"<proposed_answer>{answer}</proposed_answer>\n"
        f"{build_passages_block(docs, max_passage_chars=max_passage_chars, include_meta=False)}\n"
        "Return the verification result now."
    )
    return JUDGE_SYSTEM, user
