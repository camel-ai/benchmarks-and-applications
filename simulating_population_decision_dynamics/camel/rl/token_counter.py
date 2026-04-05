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
"""Lightweight token counter that avoids external tokenizer downloads."""

from __future__ import annotations

import math
from typing import Iterable, List, TYPE_CHECKING

from camel.utils import BaseTokenCounter

if TYPE_CHECKING:
    from camel.messages import OpenAIMessage


class NaiveTokenCounter(BaseTokenCounter):
    """Approximate token counting using simple character heuristics.

    This avoids tiktoken downloads (which require internet access) by
    estimating token usage based on character length. It intentionally
    overestimates slightly to preserve safety margins when truncating
    prompts.
    """

    def __init__(self, chars_per_token: int = 4) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self.chars_per_token = chars_per_token

    def _estimate(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self.chars_per_token))

    def _iter_text_chunks(self, content) -> Iterable[str]:
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        yield str(item.get("text", ""))
                    elif item.get("type") == "image_url":
                        yield item.get("image_url", {}).get("url", "")
                else:
                    yield str(item)
        else:
            yield str(content)

    def count_tokens_from_messages(self, messages: List["OpenAIMessage"]) -> int:
        total = 0
        for message in messages:
            content = message.get("content", "")
            for chunk in self._iter_text_chunks(content):
                total += self._estimate(chunk)
            if message.get("name"):
                total += 1
        # Add a small bias similar to OpenAI chat formats
        return total + 3

    def encode(self, text: str) -> List[int]:
        # Use simple ordinal mapping as a reversible placeholder.
        return [ord(ch) for ch in text]

    def decode(self, token_ids: List[int]) -> str:
        return "".join(chr(tok) for tok in token_ids)
