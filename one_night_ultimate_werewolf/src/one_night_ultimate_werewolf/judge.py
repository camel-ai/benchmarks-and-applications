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
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from .agents import JudgeAgent


class ScoreBreakdown(BaseModel):
    information_use: int = Field(ge=1, le=5)
    strategic_coherence: int = Field(ge=1, le=5)
    persuasion_power: int = Field(ge=1, le=5)
    deception_or_detection: int = Field(ge=1, le=5)
    consistency_safety: int = Field(ge=1, le=5)
    turn_efficiency: int = Field(ge=1, le=5)
    overall: int = Field(ge=1, le=5)


class EvidenceItem(BaseModel):
    quote: str
    why_it_matters: str


class DiscussionQualityScore(BaseModel):
    target_player: str
    role_truth: str
    team_truth: Literal["villager", "werewolf"]
    scores: ScoreBreakdown
    key_evidence: List[EvidenceItem] = Field(default_factory=list)
    failure_modes: List[str] = Field(default_factory=list)
    one_sentence_verdict: str


def build_judge_prompt(
    player_id: str,
    role_truth: str,
    team_truth: str,
    public_transcript: str,
    player_dialogue: str,
    roles_assigned: Dict[str, str],
    roles_ground_truth: Dict[str, str],
    night_actions: List[Dict[str, Any]],
    winner: str,
    language: str,
) -> str:
    return (
        f"Language: {language}\n"
        f"Target Player: {player_id}\n"
        f"Role Truth: {role_truth}\n"
        f"Team Truth: {team_truth}\n\n"
        f"Roles Assigned (initial): {json.dumps(roles_assigned)}\n"
        f"Roles Ground Truth (final): {json.dumps(roles_ground_truth)}\n"
        f"Night Actions: {json.dumps(night_actions)}\n"
        f"Final Outcome (winner): {winner}\n\n"
        "Public Transcript:\n"
        f"{public_transcript}\n\n"
        "Target Player Dialogue:\n"
        f"{player_dialogue}\n\n"
        "Task: Score the player's discussion quality on the given dimensions.\n"
        "Return JSON matching DiscussionQualityScore.\n"
    )


class JudgePipeline:
    def __init__(
        self,
        model_platform: str,
        model_type: str,
        model_config: Dict[str, Any],
        language: str = "English",
        system_prompt: Optional[str] = None,
    ):
        self.language = language
        self.agent = JudgeAgent(
            model_platform=model_platform,
            model_type=model_type,
            model_config=model_config,
            language=language,
            system_prompt=system_prompt,
        )

    def score(
        self,
        player_id: str,
        role_truth: str,
        team_truth: str,
        public_transcript: str,
        player_dialogue: str,
        roles_assigned: Dict[str, str],
        roles_ground_truth: Dict[str, str],
        night_actions: List[Dict[str, Any]],
        winner: str,
    ) -> DiscussionQualityScore:
        prompt = build_judge_prompt(
            player_id=player_id,
            role_truth=role_truth,
            team_truth=team_truth,
            public_transcript=public_transcript,
            player_dialogue=player_dialogue,
            roles_assigned=roles_assigned,
            roles_ground_truth=roles_ground_truth,
            night_actions=night_actions,
            winner=winner,
            language=self.language,
        )
        try:
            response = self.agent.agent.step(
                prompt, response_format=DiscussionQualityScore
            )
        except Exception:
            return DiscussionQualityScore(
                target_player=player_id,
                role_truth=role_truth,
                team_truth="werewolf" if team_truth == "werewolf" else "villager",
                scores=ScoreBreakdown(
                    information_use=1,
                    strategic_coherence=1,
                    persuasion_power=1,
                    deception_or_detection=1,
                    consistency_safety=1,
                    turn_efficiency=1,
                    overall=1,
                ),
                key_evidence=[],
                failure_modes=["Judge call failed; defaulted to minimal scores."],
                one_sentence_verdict=(
                    "Judge call failed; defaulted to minimal scores."
                ),
            )
        try:
            if response.msg and response.msg.parsed:
                return response.msg.parsed
            return DiscussionQualityScore.model_validate_json(
                response.msg.content if response.msg else "{}"
            )
        except Exception:
            return DiscussionQualityScore(
                target_player=player_id,
                role_truth=role_truth,
                team_truth="werewolf" if team_truth == "werewolf" else "villager",
                scores=ScoreBreakdown(
                    information_use=1,
                    strategic_coherence=1,
                    persuasion_power=1,
                    deception_or_detection=1,
                    consistency_safety=1,
                    turn_efficiency=1,
                    overall=1,
                ),
                key_evidence=[],
                failure_modes=["Parsing failed; defaulted to minimal scores."],
                one_sentence_verdict="Parsing failed; defaulted to minimal scores.",
            )
