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
"""Parsing helpers for Natural-language RL prompts."""

from __future__ import annotations

import json
import re
from typing import Optional
from loguru import logger

ANALYSIS_JSON_RE = re.compile(
    r"<\s*ANALYSIS_JSON\s*>(.*?)<\s*/\s*ANALYSIS_JSON\s*>", re.DOTALL | re.I
)
EXPLANATION_RE = re.compile(
    r"<\s*EXPLANATION\s*>(.*?)<\s*/\s*EXPLANATION\s*>", re.DOTALL | re.I
)
MCT_JSON_RE = re.compile(
    r"<\s*MCTarget_JSON\s*>(.*?)<\s*/\s*MCTarget_JSON\s*>", re.DOTALL | re.I
)

# Legacy tags for backwards compatibility
LVF_RE = re.compile(r"<\s*LVF\s*>(.*?)<\s*/\s*LVF\s*>", re.DOTALL | re.I)
MCT_RE = re.compile(r"<\s*MCTarget\s*>(.*?)<\s*/\s*MCTarget\s*>", re.DOTALL | re.I)

VAL_RE = re.compile(r"<\s*Value\s*>(-?\d*\.?\d+)\s*<\s*/\s*Value\s*>", re.I)
IMPROVED_RE = re.compile(
    r"<\s*ImprovedReasoning\s*>(.*?)<\s*/\s*ImprovedReasoning\s*>", re.DOTALL | re.I
)
ACT_RE = re.compile(r"<\s*Action\s*>([1-9])\s*<\s*/\s*Action\s*>", re.I)

_COMMENT_RE = re.compile(r"(?m)//.*$")
_TRAILING_COMMA_RE = re.compile(r",(?=\s*[}\]])")


def _sanitize_jsonish(raw: str) -> str:
    """Remove common pseudo-JSON artifacts before json.loads."""
    tmp = _COMMENT_RE.sub("", raw)
    tmp = _TRAILING_COMMA_RE.sub("", tmp)
    tmp = tmp.replace("...", "")
    return tmp


def _extract_json_block(pattern: re.Pattern, s: str) -> Optional[dict]:
    match = pattern.search(s or "")
    if not match:
        return None
    raw = match.group(1).strip()
    cleaned = _sanitize_jsonish(raw)
    try:
        return json.loads(cleaned)
    except Exception as exc:
        logger.info(f"Failed to parse JSON block: {exc}")
        logger.info(f"Raw JSON block (truncated): {raw[:800]}")
        return None


def extract_analysis_json(s: str) -> Optional[dict]:
    return _extract_json_block(ANALYSIS_JSON_RE, s)


def extract_mctarget_json(s: str) -> Optional[dict]:
    return _extract_json_block(MCT_JSON_RE, s)


def extract_explanation(s: str) -> Optional[str]:
    match = EXPLANATION_RE.search(s or "")
    return match.group(1).strip() if match else None


def extract_lvf(s: str) -> Optional[str]:
    if not s:
        return None

    analysis = extract_analysis_json(s)
    explanation = extract_explanation(s)

    if analysis:
        try:
            analysis_str = json.dumps(analysis, ensure_ascii=False, indent=2)
        except Exception:
            analysis_str = str(analysis)

        parts = [analysis_str]
        if explanation:
            parts.append("\n\n[EXPLANATION]\n" + explanation)
        return "".join(parts).strip()

    match = LVF_RE.search(s or "")
    return match.group(1).strip() if match else None


def extract_value(s: str) -> Optional[float]:
    if not s:
        return None

    match = VAL_RE.search(s or "")
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    analysis = _extract_json_block(ANALYSIS_JSON_RE, s)
    if analysis and "value" in analysis:
        try:
            return float(analysis["value"])
        except (TypeError, ValueError):
            pass

    mct = _extract_json_block(MCT_JSON_RE, s)
    if mct and "corrected_value" in mct:
        try:
            return float(mct["corrected_value"])
        except (TypeError, ValueError):
            pass

    return None


def extract_mctarget(s: str) -> Optional[str]:
    if not s:
        return None

    mct = extract_mctarget_json(s)
    explanation = extract_explanation(s)

    if mct:
        try:
            mct_str = json.dumps(mct, ensure_ascii=False, indent=2)
        except Exception:
            mct_str = str(mct)
        parts = [mct_str]
        if explanation:
            parts.append("\n\n[EXPLANATION]\n" + explanation)
        return "".join(parts).strip()

    match = MCT_RE.search(s or "")
    return match.group(1).strip() if match else None


def extract_improved(s: str) -> Optional[str]:
    match = IMPROVED_RE.search(s or "")
    return match.group(1).strip() if match else None


def extract_action(s: str) -> Optional[int]:
    match = ACT_RE.search(s or "")
    return int(match.group(1)) if match else None


def safe_text_fallback(primary: Optional[str], full: str, cap: int = 1200) -> str:
    """Fall back to the raw text when parsing fails."""
    if not primary and full:
        logger.info("Warning: parsing failed, falling back to raw text.")
        logger.info(f"Full response:\n{full.strip()[:cap]}\n{'-'*40}")

    return primary if primary else f"(fallback)\n{(full or '').strip()[:cap]}"
