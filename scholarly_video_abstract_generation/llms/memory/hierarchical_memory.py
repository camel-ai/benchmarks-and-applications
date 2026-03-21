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
 -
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
    （HMM³）

    ：
    1. Episode Memory:
    2. Semantic Memory: （RAG，）
    3. Procedural Memory:
    4. Working Memory: （CAMEL ChatHistoryMemory）

    ：
    - （Episode Memory）
    - （Procedural Memory）
    - （、、）
    - （）
    """

    def __init__(
        self,
        storage_path: Path,
        token_counter,
        token_limit: int,
        logger: Optional[logging.Logger] = None,
    ):
        """
         HMM³

        Args:
            storage_path: （: output/logs/hmm_memory）
            token_counter: CAMELtoken
            token_limit: Token
            logger:
        """
        self.logger = logger or logging.getLogger(__name__)
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.logger.info("=" * 60)
        self.logger.info("Initializing HierarchicalMultiModalMemory (HMM³)")
        self.logger.info("=" * 60)

        # Layer 1: Episode Memory（）
        self.episode_memory = EpisodeMemory(storage_path=self.storage_path / "episodes")
        self.logger.info("✓ Layer 1: Episode Memory initialized")
        self.logger.info(f"  - Storage: {self.storage_path / 'episodes'}")

        # Layer 2: Semantic Memory（）
        # ：RAGPreacher，
        #  get_context_for_planning()
        self.logger.info("✓ Layer 2: Semantic Memory (external RAG)")
        self.logger.info("  - Will use external RAG system")

        # Layer 3: Procedural Memory（）
        self.procedural_memory = ProceduralMemory(
            storage_path=self.storage_path / "procedural"
        )
        self.logger.info("✓ Layer 3: Procedural Memory initialized")
        self.logger.info(f"  - Storage: {self.storage_path / 'procedural'}")

        # Layer 4: Working Memory（）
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

    # ============ Episode Memory ============

    def record_scene(self, episode: EpisodeMetadata):
        """


        Args:
            episode:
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
        """"""
        return self.episode_memory.get_episode(scene_idx)

    def get_style_consistency_prompt(self, current_scene_idx: int, n: int = 2) -> str:
        """
        （）

        Args:
            current_scene_idx:
            n:

        Returns:

        """
        return self.episode_memory.get_style_consistency_context(current_scene_idx, n=n)

    def get_successful_generation_patterns(self, threshold: float = 0.8) -> List[Dict]:
        """


        Args:
            threshold:

        Returns:

        """
        return self.episode_memory.get_successful_patterns(threshold=threshold)

    # ============ Procedural Memory ============

    def record_tool_usage(self, record: ToolCallRecord):
        """


        Args:
            record:
        """
        self.procedural_memory.record_tool_call(record)

    def get_recommended_tool_params(
        self, tool_name: str, task_type: Optional[str] = None, min_quality: float = 0.8
    ) -> Optional[Dict]:
        """
        （）

        Args:
            tool_name:
            task_type:
            min_quality:

        Returns:

        """
        return self.procedural_memory.get_best_tool_params(
            tool_name=tool_name, task_type=task_type, min_quality=min_quality
        )

    def suggest_tool_for_task(self, task_description: str) -> str:
        """


        Args:
            task_description:

        Returns:

        """
        return self.procedural_memory.recommend_tool_for_task(task_description)

    def record_planning_strategy(self, strategy: PlanningStrategy):
        """


        Args:
            strategy:
        """
        self.procedural_memory.record_planning_strategy(strategy)

    def get_similar_planning_strategy(
        self, paper_domain: str, min_quality: float = 0.8
    ) -> Optional[PlanningStrategy]:
        """


        Args:
            paper_domain:
            min_quality:

        Returns:

        """
        return self.procedural_memory.get_similar_successful_plan(
            paper_domain=paper_domain, min_quality=min_quality
        )

    # ============ Working Memory ============

    def get_chat_memory(self) -> ChatHistoryMemory:
        """
        CAMELChatHistoryMemory（Agent）

        Returns:

        """
        return self.working_memory

    # ============ （HMM³） ============

    def get_context_for_planning(
        self,
        current_scene_idx: int,
        scene_description: str,
        rag_system=None,  # RAG
        include_tool_recommendations: bool = True,
    ) -> str:
        """
        （HMM³）

        ：
        1. （Episode Memory）
        2. （Semantic Memory/RAG）
        3. （Procedural Memory）
        4. （Procedural Memory）

        Args:
            current_scene_idx:
            scene_description:
            rag_system: RAG（）
            include_tool_recommendations:

        Returns:

        """
        context_parts = []

        # 1. Episode Memory:
        if current_scene_idx > 0:
            style_context = self.get_style_consistency_prompt(current_scene_idx, n=2)
            if style_context:
                context_parts.append(style_context)

        # 2. Semantic Memory: （RAG）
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

        # 3. Procedural Memory:
        successful_patterns = self.get_successful_generation_patterns(threshold=0.8)
        if successful_patterns:
            context_parts.append("## Successful Generation Patterns (Historical)\n")
            for i, pattern in enumerate(successful_patterns[:2], 1):  # 2
                context_parts.append(
                    f"{i}. Style: {pattern['style']}, Quality: {pattern['score']:.2f}"
                )

        # 4. Procedural Memory:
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

    # ============  ============

    def export_analytics(self) -> Dict[str, Any]:
        """


        Returns:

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


        Args:
            output_path: （storage_path/analytics.json）
        """
        if output_path is None:
            output_path = self.storage_path / "analytics.json"

        analytics = self.export_analytics()

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(analytics, f, indent=2, ensure_ascii=False)

        self.logger.info(f"✓ Analytics report saved to: {output_path}")

    def get_memory_summary(self) -> str:
        """


        Returns:

        """
        return (
            f"HMM³ Memory Summary:\n"
            f"  Episodes: {len(self.episode_memory)}\n"
            f"  Tool Calls: {len(self.procedural_memory.tool_history)}\n"
            f"  Planning Strategies: {len(self.procedural_memory.planning_history)}\n"
            f"  Avg Quality: {self.episode_memory.get_average_quality():.2f}\n"
        )

    def clear_all(self):
        """（）"""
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
