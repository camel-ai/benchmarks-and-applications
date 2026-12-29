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
"""
Text truncation utilities for CAMEL-based Agent-as-a-Judge.
"""

from typing import Optional


def truncate_string(
    text: str,
    max_tokens: int = 4000,
    model: Optional[str] = None,
    drop_mode: str = "tail",
) -> str:
    """
    Truncate a string to fit within token limits.

    Uses a simple character-based estimation (4 chars per token on average).

    Args:
        text: The text to truncate
        max_tokens: Maximum number of tokens allowed
        model: Optional model name (for future token counting)
        drop_mode: Where to drop text - "head", "tail", or "middle"

    Returns:
        Truncated text
    """
    if not text:
        return ""

    # Simple estimation: ~4 characters per token
    max_chars = max_tokens * 4

    if len(text) <= max_chars:
        return text

    if drop_mode == "head":
        # Drop from the beginning
        return "...[truncated]\n" + text[-max_chars:]
    elif drop_mode == "middle":
        # Keep beginning and end
        half = max_chars // 2
        return text[:half] + "\n...[truncated]...\n" + text[-half:]
    else:
        # Default: drop from tail
        return text[:max_chars] + "\n...[truncated]"


def count_tokens(text: str, model: Optional[str] = None) -> int:
    """
    Estimate the token count for a text.

    Args:
        text: The text to count tokens for
        model: Optional model name for accurate counting

    Returns:
        Estimated token count
    """
    if not text:
        return 0

    # Simple estimation: ~4 characters per token
    return len(text) // 4
