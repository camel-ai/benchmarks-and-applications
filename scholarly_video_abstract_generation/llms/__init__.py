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
CAMEL 集成的 LLM 模块
完全基于 CAMEL 框架实现
"""

from .camel_agents import Paper2VideoAgent, AgentFactory
from .config_loader import ConfigLoader
from .schemas import (
    HighPlan,
    HighPlanItem,
    HighPlanList,
    LowPlanDetail,
    EvaluationResult,
    HighEvaluationResult,
    VideoGenerationRequest,
    ManamCode,
    SlideContent,
)
from .rag_system import PaperRAGSystem

__all__ = [
    "Paper2VideoAgent",
    "AgentFactory",
    "ConfigLoader",
    "HighPlan",
    "HighPlanItem",
    "HighPlanList",
    "LowPlanDetail",
    "EvaluationResult",
    "HighEvaluationResult",
    "VideoGenerationRequest",
    "ManamCode",
    "SlideContent",
    "PaperRAGSystem",
]
