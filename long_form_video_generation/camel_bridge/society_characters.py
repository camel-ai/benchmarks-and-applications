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

import json
from pathlib import Path
from typing import Any

from camel_bridge import ensure_camel_on_path

ensure_camel_on_path()

from camel.societies import RolePlaying  # type: ignore  # noqa: E402


def run_camel_character_society(
    story: str,
    requirement: str,
    output_path: Path,
    *,
    chat_turn_limit: int = 4,
) -> bool:
    """
    Runs a CAMEL role-playing society that extracts character metadata from a
    story. Saves ``camel_society_characters.json`` if successful.
    """

    task_prompt = (
        "We are preparing a video adaptation. Extract all characters who appear "
        "in the story. For each, provide name, whether visible, static features "
        "(appearance, physique), and dynamic features (outfit, props). Return ONLY JSON.\n\n"
        f"Story:\n{story.strip()}\n\n"
        f"Requirements:\n{requirement.strip() or 'Capture every speaking or visible role.'}\n"
    )

    _director_prompt = (
        "You are the creative director describing the story context. "
        "Remind the character analyst to produce JSON describing each character."
    )
    _analyst_prompt = (
        "You are a character analyst. Return JSON in the format:\n"
        '{"characters":[{"name":"","is_visible":true,"static_features":"","dynamic_features":""}]}\n'
        "Do not add explanations."
    )

    role_play_session = RolePlaying(
        assistant_role_name="Character Analyst",
        user_role_name="Creative Director",
        assistant_agent_kwargs={},
        user_agent_kwargs={},
        task_prompt=task_prompt,
        with_task_specify=False,
    )

    input_msg = role_play_session.init_chat(
        "Please output the JSON immediately and finish with CAMEL_TASK_DONE."
    )

    assistant_payload = ""
    for _ in range(max(1, chat_turn_limit)):
        assistant_response, user_response = role_play_session.step(input_msg)
        if assistant_response.msgs:
            assistant_payload = assistant_response.msgs[0].content.strip()
        if assistant_response.terminated or user_response.terminated:
            break
        if assistant_response.msgs:
            input_msg = assistant_response.msgs[0]
        else:
            break

    try:
        parsed: dict[str, Any] = json.loads(assistant_payload)
    except json.JSONDecodeError:
        print(
            "[Camel] Character society failed to produce JSON. Falling back to empty list."
        )
        parsed = {"characters": []}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[Camel] Saved society character list to {output_path}")
    return True
