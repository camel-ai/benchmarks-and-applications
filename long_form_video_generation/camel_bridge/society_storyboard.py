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
from typing import List

from camel_bridge import ensure_camel_on_path

ensure_camel_on_path()

from camel.societies import RolePlaying  # type: ignore  # noqa: E402


def _format_characters(characters: List[dict]) -> str:
    lines = []
    for entry in characters:
        name = entry.get("name") or entry.get("identifier") or entry.get("id")
        if not name:
            continue
        static = entry.get("static_features") or entry.get("traits") or ""
        dynamic = entry.get("dynamic_features") or entry.get("costume") or ""
        lines.append(f"{name}: {static} / {dynamic}")
    return "\n".join(lines)


def run_camel_storyboard_society(
    script: str,
    characters: List[dict],
    requirement: str,
    output_path: Path,
    *,
    chat_turn_limit: int = 6,
) -> bool:
    """
    Runs a CAMEL role-playing session to generate storyboard and shot
    decomposition JSON. Saves the result to ``output_path`` if successful.
    """

    _director_prompt = (
        "You are a director describing the desired storyboard. "
        "Focus on requirements, tone, and scene constraints. "
        "Ask for concise JSON output from the storyboard artist."
    )
    _artist_prompt = (
        "You are a storyboard artist translating the script into shots. "
        "ONLY return JSON, no prose, following:\n"
        '{"shots":[{"idx":0,"cam_idx":0,"visual_desc":"","audio_desc":"","variation_type":"small","variation_reason":"","ff_desc":"","lf_desc":"","motion_desc":"","ff_vis_chars":["<Alice>"],"lf_vis_chars":["<Alice>"]}]}\n'
        "Use <Name> markup for characters in visual descriptions. "
        "Indices should start at 0 and be sequential. "
        "Limit to at most 12 shots."
    )

    task_prompt = (
        "We are designing a single-scene storyboard. "
        "Script:\n"
        f"{script.strip()}\n\n"
        "Characters:\n"
        f"{_format_characters(characters)}\n\n"
        "Requirements:\n"
        f"{requirement.strip() or 'Use cinematic best practices.'}\n"
    )

    role_play_session = RolePlaying(
        assistant_role_name="Storyboard Artist",
        user_role_name="Director",
        assistant_agent_kwargs={},
        user_agent_kwargs={},
        task_prompt=task_prompt,
        with_task_specify=False,
    )

    input_msg = role_play_session.init_chat(
        "Please produce the storyboard JSON immediately and close with CAMEL_TASK_DONE."
    )
    assistant_json = ""
    for _ in range(max(1, chat_turn_limit)):
        assistant_response, user_response = role_play_session.step(input_msg)
        if assistant_response.msgs:
            assistant_json = assistant_response.msgs[0].content.strip()
        if assistant_response.terminated or user_response.terminated:
            break
        if assistant_response.msgs:
            input_msg = assistant_response.msgs[0]
        else:
            break

    try:
        parsed = json.loads(assistant_json)
    except json.JSONDecodeError:
        print("[Camel] Storyboard society failed to produce valid JSON.")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[Camel] Saved society storyboard to {output_path}")
    return True
