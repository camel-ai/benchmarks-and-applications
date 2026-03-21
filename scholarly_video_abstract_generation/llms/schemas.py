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
Pydantic
 LLM

： key （SCENE, DESCRIPTION, TIME_ALLOCATION ）
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class HighPlanItem(BaseModel):
    """-"""

    SCENE: str = Field(..., description="， SCENE1, SCENE2 ")
    DESCRIPTION: str = Field(..., description="")
    TIME_ALLOCATION: str = Field(..., description="， '9 seconds'")

    class Config:
        # （）
        extra = "allow"


class HighPlanList(BaseModel):
    """-"""

    scenes: List[HighPlanItem] = Field(..., description="")


#  HighPlan
class HighPlan(BaseModel):
    """（，）"""

    scenes: List[HighPlanItem] = Field(..., description="")
    total_duration: Optional[int] = Field(None, description="（）")
    summary: Optional[str] = Field(None, description="")


class LowPlanDetail(BaseModel):
    """-"""

    style: str = Field(
        ...,
        description=": 'Slides', 'Professional', 'Captioning', 'General Video'",
    )
    audio_content: str = Field(..., description="/")
    source: Optional[str] = Field(
        "AI-generated", description="， 'Fig. 1', 'Table 1', 'AI-generated'"
    )
    prompt: str = Field(..., description="/")
    scenario: str = Field(..., description="")
    time_cost: str = Field(..., description="， '9 seconds'")

    class Config:
        extra = "allow"


class EvaluationResult(BaseModel):
    """"""

    success: bool = Field(..., alias="SUCCESS", description=" (YES=True, NO=False)")
    feedback: str = Field(..., alias="FEEDBACK", description="")
    score: Optional[float] = Field(None, description="（0-10）")
    suggestions: Optional[List[str]] = Field(default_factory=list, description="")

    class Config:
        populate_by_name = True
        extra = "allow"


class HighEvaluationResult(BaseModel):
    """-"""

    result: str = Field(..., description=": YES  NO")
    feedback: Optional[str] = Field(None, description="")

    @property
    def is_success(self) -> bool:
        return "YES" in self.result.upper()


class VideoGenerationRequest(BaseModel):
    """"""

    prompt: str = Field(..., description="")
    style: Literal["manim", "slide", "talking_head", "general_video", "captioning"] = (
        Field(..., description="")
    )
    duration: Optional[int] = Field(None, description="（）")
    audio_content: Optional[str] = Field(None, description="")


class ManamCode(BaseModel):
    """Manim"""

    code: str = Field(..., description=" Manim Python ")
    description: str = Field(..., description="")
    dependencies: Optional[List[str]] = Field(default_factory=list, description="")


class SlideContent(BaseModel):
    """"""

    title: str = Field(..., description="")
    content: str = Field(..., description="")
    layout: Optional[str] = Field("simple", description="")
