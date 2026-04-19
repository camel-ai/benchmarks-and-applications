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

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class NightSeerAction(BaseModel):
    action_type: Literal["seer_check"] = "seer_check"
    player: str
    thought: str = ""


class NightRobberAction(BaseModel):
    action_type: Literal["robber_switch"] = "robber_switch"
    switch: bool
    player: Optional[str] = None
    thought: str = ""


class NightTroublemakerAction(BaseModel):
    action_type: Literal["troublemaker_swap"] = "troublemaker_swap"
    swap: bool
    player_1: Optional[str] = None
    player_2: Optional[str] = None
    thought: str = ""


class DaySpeechAction(BaseModel):
    action_type: Literal["speech"] = "speech"
    speech: str
    vote_intent: Optional[str] = None
    belief: str = ""
    strategy: str = ""
    thought: str = ""


class VoteAction(BaseModel):
    action_type: Literal["vote"] = "vote"
    player: str
    thought: str = ""


class ClaimsTableItem(BaseModel):
    speaker: str
    claim: str
    type: Literal[
        "role_claim",
        "info_claim",
        "vote_intent",
        "accusation",
        "defense",
    ]
    credibility: int = Field(ge=0, le=100)


class SuspectItem(BaseModel):
    player: str
    reason: str
    confidence: int = Field(ge=0, le=100)


class InconsistencyItem(BaseModel):
    players_involved: List[str]
    issue: str
    severity: int = Field(ge=0, le=100)


class AnalystOutput(BaseModel):
    state_summary: str
    claims_table: List[ClaimsTableItem] = Field(default_factory=list)
    top_suspects: List[SuspectItem] = Field(default_factory=list)
    key_questions: List[str] = Field(default_factory=list)
    inconsistencies: List[InconsistencyItem] = Field(default_factory=list)


class StrategistOutput(BaseModel):
    strategic_goal: str
    stance: Literal[
        "villager_push",
        "villager_probe",
        "wolf_misdirect",
        "wolf_frame",
        "wolf_deflect",
        "neutral_probe",
    ]
    target_player: str
    core_story: str
    talking_points: List[str] = Field(default_factory=list)
    proposed_vote: Optional[str] = None
    risk_notes: List[str] = Field(default_factory=list)


class RiskItem(BaseModel):
    risk: str
    severity: int = Field(ge=0, le=100)
    fix: str


class CriticOutput(BaseModel):
    risk_score: int = Field(ge=0, le=100)
    main_risks: List[RiskItem] = Field(default_factory=list)
    safe_alternatives: List[str] = Field(default_factory=list)
    must_avoid: List[str] = Field(default_factory=list)
    recommended_vote: Optional[str] = None
