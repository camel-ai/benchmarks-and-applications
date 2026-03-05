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
from typing import List

from camel_bridge import ensure_camel_on_path

ensure_camel_on_path()

from camel.societies import RolePlaying  # type: ignore  # noqa: E402
from interfaces import CharacterInScene, ShotBriefDescription, ShotDescription  # noqa: E402


def _character_idx_map(characters: List[CharacterInScene]) -> dict:
    return {
        character.identifier_in_scene.strip().lower(): character.idx
        for character in characters
    }


class CamelStoryboardArtist:
    """
    Storyboard + decomposition powered by CAMEL RolePlaying instead of raw
    LangChain prompts. Acts as a drop-in replacement for StoryboardArtist;
    returns identical interface types.
    """

    def __init__(self, chat_turn_limit: int = 6):
        self.chat_turn_limit = chat_turn_limit

    @staticmethod
    def _run_role_play(task_prompt: str, init_message: str, turn_limit: int) -> str:
        role_play_session = RolePlaying(
            assistant_role_name="Storyboard Artist",
            user_role_name="Director",
            task_prompt=task_prompt,
            with_task_specify=False,
        )

        input_msg = role_play_session.init_chat(init_message)
        transcript = []
        for _ in range(max(1, turn_limit)):
            assistant_response, user_response = role_play_session.step(input_msg)
            if assistant_response.msgs:
                transcript.append(assistant_response.msgs[0].content.strip())
            if assistant_response.terminated or user_response.terminated:
                break
            if assistant_response.msgs:
                input_msg = assistant_response.msgs[0]
            else:
                break
        return "\n\n".join(transcript).strip()

    def design_storyboard(
        self,
        script: str,
        characters: List[CharacterInScene],
        user_requirement: str = "",
    ) -> List[ShotBriefDescription]:
        char_lines = "\n".join(
            f"{char.identifier_in_scene}: {char.static_features} / {char.dynamic_features}"
            for char in characters
        )
        requirement_text = (
            user_requirement.strip() or "Follow cinematic best practices."
        )

        task_prompt = (
            "You are collaborating with a director to build a storyboard for a single scene.\n"
            "Read the script and output ONLY valid JSON (no prose) in the format:\n"
            '[{"idx":0,"cam_idx":0,"visual_desc":"...","audio_desc":"..."}].\n'
            "Include at most 12 shots. Always enclose visible character names using <Name>.\n"
            "Set cam_idx sequentially and mark idx starting from 0.\n"
            f"Script:\n{script.strip()}\n\nCharacters:\n{char_lines}\n\n"
            f"Requirements:\n{requirement_text}\n"
        )

        response_text = self._run_role_play(
            task_prompt,
            "Provide the storyboard JSON now and finish with CAMEL_TASK_DONE.",
            self.chat_turn_limit,
        )
        try:
            storyboard_payload = json.loads(response_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Failed to parse CAMEL storyboard JSON: {exc}\nResponse:\n{response_text}"
            ) from exc

        shots: List[ShotBriefDescription] = []
        for entry in storyboard_payload:
            shots.append(
                ShotBriefDescription(
                    idx=int(entry.get("idx", len(shots))),
                    is_last=False,
                    cam_idx=int(entry.get("cam_idx", len(shots))),
                    visual_desc=entry.get("visual_desc", "").strip(),
                    audio_desc=entry.get("audio_desc", "").strip(),
                )
            )
        if shots:
            shots[-1].is_last = True
        return shots

    def decompose_visual_description(
        self,
        shot_brief_desc: ShotBriefDescription,
        characters: List[CharacterInScene],
    ) -> ShotDescription:
        char_map = _character_idx_map(characters)
        char_list = "\n".join(
            f"{idx}: {char.identifier_in_scene}" for idx, char in enumerate(characters)
        )

        task_prompt = (
            "You are a cinematographer translating storyboard shots into detailed descriptions.\n"
            "Return JSON with keys: variation_type, variation_reason, ff_desc, lf_desc, motion_desc.\n"
            "Also include ff_vis_char_idxs and lf_vis_char_idxs as arrays of character indices (see list below).\n"
            "Shot description:\n"
            f"{shot_brief_desc.visual_desc}\n\nCharacters:\n{char_list}\n"
        )
        response_text = self._run_role_play(
            task_prompt,
            "Produce the JSON now with no extra commentary.",
            2,
        )
        try:
            payload = json.loads(response_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Failed to parse CAMEL decomposition JSON: {exc}\nResponse:\n{response_text}"
            ) from exc

        def map_indices(entries):
            indices = []
            if isinstance(entries, list):
                for token in entries:
                    if isinstance(token, int):
                        indices.append(token)
                        continue
                    name = str(token).strip().lower()
                    if name.startswith("<") and name.endswith(">"):
                        name = name[1:-1]
                    idx = char_map.get(name)
                    if idx is not None:
                        indices.append(idx)
            return indices

        return ShotDescription(
            idx=shot_brief_desc.idx,
            is_last=shot_brief_desc.is_last,
            cam_idx=shot_brief_desc.cam_idx,
            visual_desc=shot_brief_desc.visual_desc,
            variation_type=payload.get("variation_type", "medium"),
            variation_reason=payload.get("variation_reason", ""),
            ff_desc=payload.get("ff_desc", shot_brief_desc.visual_desc),
            ff_vis_char_idxs=map_indices(payload.get("ff_vis_char_idxs", [])),
            lf_desc=payload.get("lf_desc", shot_brief_desc.visual_desc),
            lf_vis_char_idxs=map_indices(payload.get("lf_vis_char_idxs", [])),
            motion_desc=payload.get("motion_desc", ""),
            audio_desc=shot_brief_desc.audio_desc,
        )
