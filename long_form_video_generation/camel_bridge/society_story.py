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

from pathlib import Path

from camel_bridge import ensure_camel_on_path

ensure_camel_on_path()

from camel.societies import RolePlaying  # type: ignore  # noqa: E402


def run_camel_story_society(
    idea: str,
    requirement: str,
    style: str,
    output_path: Path,
    *,
    chat_turn_limit: int = 6,
) -> bool:
    """
    Uses CAMEL RolePlaying (Producer vs. Screenwriter) to produce a textual
    story. Saves ``camel_society_story.txt`` on success.
    """

    _producer_prompt = (
        "You are the producer describing the project expectations and "
        "constraints to the screenwriter. Emphasize tone, pacing, and key "
        "visual motifs."
    )
    _writer_prompt = (
        "You are the screenwriter. Expand the idea into a vivid story "
        "narrative (3-5 paragraphs). Highlight characters, setting, and "
        "emotional beats. Do not return JSON—just plain text."
    )

    task_prompt = (
        "We are developing a cinematic short film concept.\n"
        f"Idea:\n{idea.strip()}\n\n"
        f"User requirement:\n{requirement.strip() or 'Follow cinematic best practices.'}\n\n"
        f"Visual style:\n{style.strip() or 'Not specified'}\n"
    )

    role_play_session = RolePlaying(
        assistant_role_name="Screenwriter",
        user_role_name="Producer",
        assistant_agent_kwargs={},
        user_agent_kwargs={},
        task_prompt=task_prompt,
        with_task_specify=False,
    )

    input_msg = role_play_session.init_chat(
        "Please draft the story now and conclude with CAMEL_TASK_DONE."
    )
    story_text = ""
    for _ in range(max(1, chat_turn_limit)):
        assistant_response, user_response = role_play_session.step(input_msg)
        if assistant_response.msgs:
            story_text = assistant_response.msgs[0].content.strip()
        if assistant_response.terminated or user_response.terminated:
            break
        if assistant_response.msgs:
            input_msg = assistant_response.msgs[0]
        else:
            break

    if not story_text:
        print("[Camel] Story society returned empty output.")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(story_text, encoding="utf-8")
    print(f"[Camel] Saved society story to {output_path}")
    return True
