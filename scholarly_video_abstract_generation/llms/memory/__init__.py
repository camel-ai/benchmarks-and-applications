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
CAMEL Memory Management Module for Paper2Video

提供分层混合记忆管理系统（HMM³）：
1. Episode Memory: 场景级结构化记忆（原始 + 向量化）
2. Procedural Memory: 工具调用和策略学习记忆
3. Hierarchical Memory: 整合所有记忆层的统一接口
4. Context Summarizer: 渐进式上下文总结
5. Workflow Memory: 工作流记忆管理
"""

from .episode_memory import EpisodeMemory, EpisodeMetadata
from .vector_episode_memory import VectorEpisodeMemory
from .procedural_memory import ProceduralMemory, ToolCallRecord, PlanningStrategy
from .context_summarizer import ProgressiveContextSummarizer, ContextSummary
from .workflow_memory import EnhancedWorkflowMemory, VideoGenerationWorkflow
from .hierarchical_memory import HierarchicalMultiModalMemory

__all__ = [
    # Episode Memory
    "EpisodeMemory",
    "EpisodeMetadata",
    "VectorEpisodeMemory",
    # Procedural Memory
    "ProceduralMemory",
    "ToolCallRecord",
    "PlanningStrategy",
    # Context Summarizer
    "ProgressiveContextSummarizer",
    "ContextSummary",
    # Workflow Memory
    "EnhancedWorkflowMemory",
    "VideoGenerationWorkflow",
    # Hierarchical Memory
    "HierarchicalMultiModalMemory",
]
