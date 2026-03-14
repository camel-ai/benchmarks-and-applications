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
from __future__ import annotations

import re
from typing import Any


CHINESE_EXAMPLES = """
1. 指挥官，我们正在面对的这场战争在力量对比上前所未有地失衡，所以我认为在很长一段时间里，太空军面临的最大威胁会是失败主义。
2. （拍桌）这就是你说的厚礼？
3. （怀疑地）你为什么一直盯着那片树篱？
4. 坐下。（指着床）
"""

ENGLISH_EXAMPLES = """
1. Commander, the war we are facing now is so imbalanced in terms of power that it is unprecedented in human history. Therefore, I believe that for a long period, the greatest threat to the Space Force will be defeatism.
2. (Bangs hand on the table) This is the grand gift you spoke of?
3. (Suspiciously) Why are you staring at the hedge?
4. Sit down. (Points at the bed)
"""

LANGUAGE_MOTIVATIONS = {
    "Chinese": "参与到当前对话场景中，根据自己的性格和背景做出反应。",
    "English": (
        "Engage in the current dialogue scenario and respond according to "
        "your character's personality and background."
    ),
}


def build_dialogue_history(
    dialogue_list: list[dict[str, Any]],
    target_index: int,
) -> str:
    return "\n".join(
        f"{item.get('character', 'Unknown')}: {item.get('message', '')}"
        for item in dialogue_list[:target_index]
    )


def format_dialogue_history(dialogue_history: list[dict[str, Any]]) -> str:
    if not dialogue_history:
        return "No dialogue history"
    return "\n".join(
        f"{item.get('character', 'Unknown')}: {item.get('message', '')}"
        for item in dialogue_history
    )


def extract_character_response(full_response: str | None) -> str:
    cleaned = re.sub(r"\[.*?\]", "", full_response or "").strip()
    cleaned = cleaned.strip('"').strip("'").strip()
    return cleaned or (full_response or "").strip()


def language_examples(language: str) -> str:
    return CHINESE_EXAMPLES if language in {"Chinese", "zh"} else ENGLISH_EXAMPLES


def language_motivation(language: str) -> str:
    return LANGUAGE_MOTIVATIONS.get(language, LANGUAGE_MOTIVATIONS["English"])
