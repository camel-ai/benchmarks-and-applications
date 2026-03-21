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
Hierarchical Multi-Modal Memory (HMM³)
分层混合记忆管理系统 - 整合所有记忆层的统一接口
"""

from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
import json

from camel.memories import ChatHistoryMemory, ScoreBasedContextCreator
from .episode_memory import EpisodeMemory, EpisodeMetadata
from .procedural_memory import ProceduralMemory, ToolCallRecord, PlanningStrategy


class HierarchicalMultiModalMemory:
    """
    分层混合记忆管理系统（HMM³）

    整合四层记忆：
    1. Episode Memory: 场景级结构化记忆
    2. Semantic Memory: 语义向量记忆（RAG系统，外部提供）
    3. Procedural Memory: 工具调用和策略记忆
    4. Working Memory: 短期对话记忆（CAMEL ChatHistoryMemory）

    核心创新：
    - 跨场景一致性维护（Episode Memory）
    - 工具调用自适应优化（Procedural Memory）
    - 多模态上下文融合（整合视觉、音频、文本特征）
    - 分层记忆检索（根据任务类型选择合适的记忆层）
    """

    def __init__(
        self,
        storage_path: Path,
        token_counter,
        token_limit: int,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化 HMM³ 记忆系统

        Args:
            storage_path: 存储根路径（例如: output/logs/hmm_memory）
            token_counter: CAMEL模型的token计数器
            token_limit: Token限制
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.logger.info("=" * 60)
        self.logger.info("Initializing HierarchicalMultiModalMemory (HMM³)")
        self.logger.info("=" * 60)

        # Layer 1: Episode Memory（场景级记忆）
        self.episode_memory = EpisodeMemory(storage_path=self.storage_path / "episodes")
        self.logger.info("✓ Layer 1: Episode Memory initialized")
        self.logger.info(f"  - Storage: {self.storage_path / 'episodes'}")

        # Layer 2: Semantic Memory（语义记忆）
        # 注意：RAG系统在Preacher中已经初始化，这里不重复
        # 通过 get_context_for_planning() 方法提供接口
        self.logger.info("✓ Layer 2: Semantic Memory (external RAG)")
        self.logger.info("  - Will use external RAG system")

        # Layer 3: Procedural Memory（程序性记忆）
        self.procedural_memory = ProceduralMemory(
            storage_path=self.storage_path / "procedural"
        )
        self.logger.info("✓ Layer 3: Procedural Memory initialized")
        self.logger.info(f"  - Storage: {self.storage_path / 'procedural'}")

        # Layer 4: Working Memory（工作记忆）
        context_creator = ScoreBasedContextCreator(
            token_counter=token_counter,
            token_limit=token_limit,
        )
        self.working_memory = ChatHistoryMemory(
            context_creator=context_creator,
        )
        self.logger.info("✓ Layer 4: Working Memory initialized")
        self.logger.info("  - Type: CAMEL ChatHistoryMemory")

        self.logger.info("=" * 60)
        self.logger.info("HMM³ initialization complete")
        self.logger.info("=" * 60)

    # ============ Episode Memory接口 ============

    def record_scene(self, episode: EpisodeMetadata):
        """
        记录完成的场景

        Args:
            episode: 场景元数据
        """
        self.episode_memory.add_episode(episode)

        # Handle both dict and object types
        if isinstance(episode, dict):
            episode_summary = f"Scene {episode.get('scene_idx', 'N/A')}"
        elif hasattr(episode, "summary"):
            episode_summary = episode.summary()
        else:
            episode_summary = str(episode)

        self.logger.info(f"✓ Recorded episode: {episode_summary}")

    def get_episode(self, scene_idx: int) -> Optional[EpisodeMetadata]:
        """获取指定场景的记忆"""
        return self.episode_memory.get_episode(scene_idx)

    def get_style_consistency_prompt(self, current_scene_idx: int, n: int = 2) -> str:
        """
        生成风格一致性提示（用于低层规划）

        Args:
            current_scene_idx: 当前场景索引
            n: 参考的前序场景数量

        Returns:
            格式化的风格参考文本
        """
        return self.episode_memory.get_style_consistency_context(current_scene_idx, n=n)

    def get_successful_generation_patterns(self, threshold: float = 0.8) -> List[Dict]:
        """
        获取历史成功的生成模式

        Args:
            threshold: 质量分数阈值

        Returns:
            成功模式列表
        """
        return self.episode_memory.get_successful_patterns(threshold=threshold)

    # ============ Procedural Memory接口 ============

    def record_tool_usage(self, record: ToolCallRecord):
        """
        记录工具调用

        Args:
            record: 工具调用记录
        """
        self.procedural_memory.record_tool_call(record)

    def get_recommended_tool_params(
        self, tool_name: str, task_type: Optional[str] = None, min_quality: float = 0.8
    ) -> Optional[Dict]:
        """
        获取推荐的工具参数（基于历史成功记录）

        Args:
            tool_name: 工具名称
            task_type: 任务类型
            min_quality: 最低质量要求

        Returns:
            推荐参数字典
        """
        return self.procedural_memory.get_best_tool_params(
            tool_name=tool_name, task_type=task_type, min_quality=min_quality
        )

    def suggest_tool_for_task(self, task_description: str) -> str:
        """
        基于历史推荐工具

        Args:
            task_description: 任务描述

        Returns:
            推荐的工具名称
        """
        return self.procedural_memory.recommend_tool_for_task(task_description)

    def record_planning_strategy(self, strategy: PlanningStrategy):
        """
        记录规划策略

        Args:
            strategy: 规划策略记录
        """
        self.procedural_memory.record_planning_strategy(strategy)

    def get_similar_planning_strategy(
        self, paper_domain: str, min_quality: float = 0.8
    ) -> Optional[PlanningStrategy]:
        """
        获取相似的成功规划策略

        Args:
            paper_domain: 论文领域
            min_quality: 最低质量要求

        Returns:
            成功的规划策略
        """
        return self.procedural_memory.get_similar_successful_plan(
            paper_domain=paper_domain, min_quality=min_quality
        )

    # ============ Working Memory接口 ============

    def get_chat_memory(self) -> ChatHistoryMemory:
        """
        获取CAMEL的ChatHistoryMemory（用于Agent）

        Returns:
            工作记忆实例
        """
        return self.working_memory

    # ============ 综合查询接口（HMM³核心创新） ============

    def get_context_for_planning(
        self,
        current_scene_idx: int,
        scene_description: str,
        rag_system=None,  # 外部传入的RAG系统
        include_tool_recommendations: bool = True,
    ) -> str:
        """
        为规划生成综合上下文（HMM³的核心功能）

        整合：
        1. 前序场景的风格信息（Episode Memory）
        2. 论文相关内容（Semantic Memory/RAG）
        3. 成功的历史模式（Procedural Memory）
        4. 推荐的工具和参数（Procedural Memory）

        Args:
            current_scene_idx: 当前场景索引
            scene_description: 场景描述
            rag_system: RAG系统实例（外部传入）
            include_tool_recommendations: 是否包含工具推荐

        Returns:
            格式化的综合上下文文本
        """
        context_parts = []

        # 1. Episode Memory: 风格一致性
        if current_scene_idx > 0:
            style_context = self.get_style_consistency_prompt(current_scene_idx, n=2)
            if style_context:
                context_parts.append(style_context)

        # 2. Semantic Memory: 论文内容（通过RAG）
        if rag_system:
            try:
                paper_context = rag_system.get_context_for_scene(
                    scene_description=scene_description, top_k=3
                )
                if paper_context:
                    context_parts.append("## Relevant Paper Content\n")
                    context_parts.append(paper_context)
            except Exception as e:
                self.logger.warning(f"RAG retrieval failed: {e}")

        # 3. Procedural Memory: 成功模式
        successful_patterns = self.get_successful_generation_patterns(threshold=0.8)
        if successful_patterns:
            context_parts.append("## Successful Generation Patterns (Historical)\n")
            for i, pattern in enumerate(successful_patterns[:2], 1):  # 取前2个
                context_parts.append(
                    f"{i}. Style: {pattern['style']}, Quality: {pattern['score']:.2f}"
                )

        # 4. Procedural Memory: 工具推荐
        if include_tool_recommendations:
            recommended_tool = self.suggest_tool_for_task(scene_description)
            recommended_params = self.get_recommended_tool_params(
                tool_name=recommended_tool, min_quality=0.7
            )

            if recommended_params:
                context_parts.append("\n## Recommended Tool\n")
                context_parts.append(
                    f"Based on historical performance, consider using: **{recommended_tool}**"
                )

        return "\n\n".join(context_parts)

    # ============ 分析和报告 ============

    def export_analytics(self) -> Dict[str, Any]:
        """
        导出记忆系统分析报告

        Returns:
            包含所有记忆层统计信息的字典
        """
        analytics = {
            "timestamp": str(Path(self.storage_path).stat().st_mtime),
            "episode_memory": {
                "total_episodes": len(self.episode_memory),
                "average_quality": self.episode_memory.get_average_quality(),
                "style_distribution": self.episode_memory.get_style_distribution(),
            },
            "procedural_memory": {
                "tool_performance": self.procedural_memory.get_tool_performance_report(),
                "planning_performance": self.procedural_memory.get_planning_performance_report(),
            },
        }
        return analytics

    def save_analytics_report(self, output_path: Optional[Path] = None):
        """
        保存分析报告到文件

        Args:
            output_path: 输出路径（默认为storage_path/analytics.json）
        """
        if output_path is None:
            output_path = self.storage_path / "analytics.json"

        analytics = self.export_analytics()

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(analytics, f, indent=2, ensure_ascii=False)

        self.logger.info(f"✓ Analytics report saved to: {output_path}")

    def get_memory_summary(self) -> str:
        """
        获取记忆系统简要摘要

        Returns:
            格式化的摘要文本
        """
        return (
            f"HMM³ Memory Summary:\n"
            f"  Episodes: {len(self.episode_memory)}\n"
            f"  Tool Calls: {len(self.procedural_memory.tool_history)}\n"
            f"  Planning Strategies: {len(self.procedural_memory.planning_history)}\n"
            f"  Avg Quality: {self.episode_memory.get_average_quality():.2f}\n"
        )

    def clear_all(self):
        """清空所有记忆（谨慎使用）"""
        self.logger.warning("Clearing all memory layers...")
        self.episode_memory.clear()
        self.procedural_memory.clear()
        self.logger.warning("All memory cleared!")

    def __repr__(self):
        return (
            f"HierarchicalMultiModalMemory("
            f"episodes={len(self.episode_memory)}, "
            f"tool_calls={len(self.procedural_memory.tool_history)})"
        )
