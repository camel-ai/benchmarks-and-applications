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
from typing import List, Dict

from camel_bridge import ensure_camel_on_path

ensure_camel_on_path()

from camel.societies import RolePlaying  # type: ignore  # noqa: E402


def run_camel_reference_society(
    shot_idx: int,
    frame_type: str,
    frame_description: str,
    candidates: List[Dict[str, str]],
    output_path: Path,
    *,
    chat_turn_limit: int = 3,
) -> bool:
    """
    Uses CAMEL to decide which reference images to use and craft a prompt.
    ``candidates`` should be a list of dicts with keys ``index`` and ``text``.
    """

    if not candidates:
        return False

    candidate_text = "\n".join(
        f"[{candidate['index']}] {candidate.get('text', '')}"
        for candidate in candidates
    )

    task_prompt = (
        "You are selecting reference imagery for a text-to-image model. "
        "Choose the most relevant descriptions from the provided list and craft "
        "a concise generation prompt. Return ONLY JSON with keys "
        "`reference_indices` (list of ints) and `text_prompt`.\n\n"
        f"Shot {shot_idx} ({frame_type}) description:\n{frame_description.strip()}\n\n"
        f"Candidates:\n{candidate_text}\n"
    )

    _director_prompt = (
        "You are the director. Emphasize continuity and remind the designer "
        "to respond with JSON only."
    )
    _designer_prompt = (
        "You are the image designer. Select up to 4 references. "
        "JSON schema: "
        '{"reference_indices":[0,1],"text_prompt":"..."}'
    )

    role_play_session = RolePlaying(
        assistant_role_name="Image Designer",
        user_role_name="Director",
        assistant_agent_kwargs={},
        user_agent_kwargs={},
        task_prompt=task_prompt,
        with_task_specify=False,
    )

    input_msg = role_play_session.init_chat(
        "Provide the JSON now; do not append explanations."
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
        parsed = json.loads(assistant_payload)
        indices = parsed.get("reference_indices", [])
        prompt = parsed.get("text_prompt", "")
        if not isinstance(indices, list) or not prompt:
            raise ValueError("Missing fields")
    except Exception:
        print(f"[Camel] Reference society failed for shot {shot_idx} {frame_type}.")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[Camel] Saved society reference selection for shot {shot_idx} ({frame_type})."
    )
    return True
