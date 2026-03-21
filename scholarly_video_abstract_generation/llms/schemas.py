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
Pydantic 数据模型定义
用于 LLM 结构化输出的类型定义

注意：字段名需要与原有代码中的 key 匹配（SCENE, DESCRIPTION, TIME_ALLOCATION 等大写格式）
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class HighPlanItem(BaseModel):
    """高层规划中的单个场景 - 匹配原有数据格式"""

    SCENE: str = Field(..., description="场景标题，如 SCENE1, SCENE2 等")
    DESCRIPTION: str = Field(..., description="场景描述")
    TIME_ALLOCATION: str = Field(..., description="时间分配，如 '9 seconds'")

    class Config:
        # 允许额外字段（兼容旧数据）
        extra = "allow"


class HighPlanList(BaseModel):
    """高层规划列表 - 用于结构化输出"""

    scenes: List[HighPlanItem] = Field(..., description="场景列表")


# 保留旧的 HighPlan 用于兼容
class HighPlan(BaseModel):
    """完整的高层规划（旧格式，保留兼容）"""

    scenes: List[HighPlanItem] = Field(..., description="场景列表")
    total_duration: Optional[int] = Field(None, description="总时长（秒）")
    summary: Optional[str] = Field(None, description="规划摘要")


class LowPlanDetail(BaseModel):
    """低层规划详情 - 匹配原有数据格式"""

    style: str = Field(
        ...,
        description="视觉风格: 'Slides', 'Professional', 'Captioning', 'General Video'",
    )
    audio_content: str = Field(..., description="音频文本内容/旁白")
    source: Optional[str] = Field(
        "AI-generated", description="素材来源，如 'Fig. 1', 'Table 1', 'AI-generated'"
    )
    prompt: str = Field(..., description="视频/图像生成提示词")
    scenario: str = Field(..., description="场景描述")
    time_cost: str = Field(..., description="时间成本，如 '9 seconds'")

    class Config:
        extra = "allow"


class EvaluationResult(BaseModel):
    """评估结果"""

    success: bool = Field(
        ..., alias="SUCCESS", description="是否通过评估 (YES=True, NO=False)"
    )
    feedback: str = Field(..., alias="FEEDBACK", description="反馈意见")
    score: Optional[float] = Field(None, description="评分（0-10）")
    suggestions: Optional[List[str]] = Field(
        default_factory=list, description="改进建议"
    )

    class Config:
        populate_by_name = True
        extra = "allow"


class HighEvaluationResult(BaseModel):
    """高层规划评估结果 - 简化版"""

    result: str = Field(..., description="评估结果: YES 或 NO")
    feedback: Optional[str] = Field(None, description="反馈意见")

    @property
    def is_success(self) -> bool:
        return "YES" in self.result.upper()


class VideoGenerationRequest(BaseModel):
    """视频生成请求"""

    prompt: str = Field(..., description="生成提示词")
    style: Literal["manim", "slide", "talking_head", "general_video", "captioning"] = (
        Field(..., description="视频风格")
    )
    duration: Optional[int] = Field(None, description="时长（秒）")
    audio_content: Optional[str] = Field(None, description="音频内容")


class ManamCode(BaseModel):
    """Manim 动画代码"""

    code: str = Field(..., description="完整的 Manim Python 代码")
    description: str = Field(..., description="代码功能描述")
    dependencies: Optional[List[str]] = Field(
        default_factory=list, description="依赖的库"
    )


class SlideContent(BaseModel):
    """幻灯片内容"""

    title: str = Field(..., description="幻灯片标题")
    content: str = Field(..., description="幻灯片内容文本")
    layout: Optional[str] = Field("simple", description="布局样式")
