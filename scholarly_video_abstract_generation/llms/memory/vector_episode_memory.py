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
Vector Episode Memory - 向量化的场景记忆

基于 CAMEL 技术报告的 VectorDBMemory 实现
支持语义检索相似的历史场景
"""

from pathlib import Path
from typing import List, Optional, Dict, Any
import json
import logging

from camel.storages.vectordb_storages import ChromaStorage, VectorRecord, VectorDBQuery
from camel.embeddings import SentenceTransformerEncoder

from .episode_memory import EpisodeMetadata


class VectorEpisodeMemory:
    """
    向量化的场景记忆管理器

    核心功能:
    1. 将场景元数据向量化存储
    2. 支持语义检索相似场景
    3. 按质量分数过滤
    4. 跨会话持久化
    5. 保留原有 JSON 存储（完整元数据）

    使用场景:
    - 低层规划时，检索"风格相似且质量高"的历史场景
    - 工具参数推荐，检索"任务相似且成功"的场景
    - 跨会话复用成功模式
    """

    def __init__(
        self,
        storage_path: Path,
        embedding_model: str = "all-MiniLM-L6-v2",
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化向量化场景记忆

        Args:
            storage_path: 存储路径
            embedding_model: 嵌入模型名称（SentenceTransformer）
            logger: 日志记录器
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)

        # 初始化嵌入模型
        try:
            self.embedding = SentenceTransformerEncoder(model_name=embedding_model)
            self.logger.info(f"✅ Embedding model loaded: {embedding_model}")
        except Exception as e:
            self.logger.error(f"❌ Failed to load embedding model: {e}")
            raise

        # 初始化向量数据库
        try:
            self.vector_db = ChromaStorage(
                vector_dim=384,  # all-MiniLM-L6-v2 维度
                collection_name="episodes",
                client_type="persistent",
                path=str(self.storage_path / "episode_vectors"),
            )
            self.logger.info(
                f"✅ Vector DB initialized at: {self.storage_path / 'episode_vectors'}"
            )
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize vector DB: {e}")
            raise

        # JSON 存储（完整元数据）
        self.metadata_file = self.storage_path / "episodes.json"
        self.episodes_metadata: Dict[int, EpisodeMetadata] = {}  # scene_idx -> metadata

        # 加载现有数据
        self._load_metadata()

    def add_episode(self, episode: EpisodeMetadata):
        """
        添加场景记忆（同时存储向量和完整元数据）

        Args:
            episode: 场景元数据
        """
        try:
            # 1. 生成场景描述文本（用于向量化）
            description = self._create_episode_description(episode)

            # 2. 生成向量嵌入
            embedding = self.embedding.embed(description)

            # 3. 创建 VectorRecord
            record = VectorRecord(
                id=f"episode_{episode.scene_idx}",
                vector=embedding,
                payload={
                    "scene_idx": episode.scene_idx,
                    "style": episode.style,
                    "duration": episode.duration,
                    "quality_score": episode.quality_score or 0.0,
                    "timestamp": episode.timestamp.isoformat(),
                    # 简化的特征（用于快速过滤）
                    "color_palette": episode.visual_style.get("color_palette", ""),
                    "composition": episode.visual_style.get("composition", ""),
                    "voice": episode.audio_features.get("voice", ""),
                },
            )

            # 4. 添加到向量数据库
            self.vector_db.add([record])

            # 5. 保存完整元数据到 JSON
            self.episodes_metadata[episode.scene_idx] = episode
            self._save_metadata()

            self.logger.info(f"✅ Episode {episode.scene_idx} added to vector memory")

        except Exception as e:
            self.logger.error(f"❌ Failed to add episode {episode.scene_idx}: {e}")
            raise

    def find_similar_episodes(
        self,
        query: str,
        top_k: int = 3,
        min_quality: float = 0.7,
        exclude_indices: Optional[List[int]] = None,
    ) -> List[EpisodeMetadata]:
        """
        检索语义相似的高质量场景

        Args:
            query: 查询文本（场景描述、风格要求等）
            top_k: 返回的结果数量
            min_quality: 最低质量分数过滤
            exclude_indices: 排除的场景索引（如当前场景）

        Returns:
            相似场景列表（按相似度降序）
        """
        try:
            # 1. 生成查询向量
            query_embedding = self.embedding.embed(query)

            # 2. 向量检索（多检索一些，用于过滤）
            query_obj = VectorDBQuery(
                query_vector=query_embedding,
                top_k=top_k * 3,  # 预检索更多，留出过滤空间
            )

            results = self.vector_db.query(query_obj)

            # 3. 过滤和排序
            similar_episodes = []
            for result in results:
                payload = result.record.payload or {}
                scene_idx = payload.get("scene_idx")

                # 过滤条件
                if scene_idx is None:
                    continue
                if exclude_indices and scene_idx in exclude_indices:
                    continue
                if payload.get("quality_score", 0) < min_quality:
                    continue

                # 加载完整元数据
                if scene_idx in self.episodes_metadata:
                    episode = self.episodes_metadata[scene_idx]
                    similar_episodes.append((episode, result.similarity))

            # 4. 按相似度排序并返回 top_k
            similar_episodes.sort(key=lambda x: x[1], reverse=True)
            top_episodes = [ep for ep, _ in similar_episodes[:top_k]]

            self.logger.info(
                f"🔍 Found {len(top_episodes)} similar episodes for query: '{query[:50]}...'"
            )
            return top_episodes

        except Exception as e:
            self.logger.error(f"❌ Failed to find similar episodes: {e}")
            return []

    def find_similar_by_style(
        self, style: str, top_k: int = 3, min_quality: float = 0.7
    ) -> List[EpisodeMetadata]:
        """
        根据风格查找相似场景（快捷方法）

        Args:
            style: 风格名称（"Professional", "Slides", 等）
            top_k: 返回数量
            min_quality: 最低质量

        Returns:
            相似场景列表
        """
        query = f"Generate a {style} style video scene"
        return self.find_similar_episodes(query, top_k, min_quality)

    def get_best_episodes(
        self, top_k: int = 5, min_quality: float = 0.8
    ) -> List[EpisodeMetadata]:
        """
        获取质量最高的场景（用于学习成功模式）

        Args:
            top_k: 返回数量
            min_quality: 最低质量阈值

        Returns:
            高质量场景列表（按质量降序）
        """
        # 从元数据中筛选
        high_quality = [
            ep
            for ep in self.episodes_metadata.values()
            if ep.quality_score and ep.quality_score >= min_quality
        ]

        # 按质量分数降序排序
        high_quality.sort(key=lambda x: x.quality_score or 0, reverse=True)

        return high_quality[:top_k]

    def get_episode(self, scene_idx: int) -> Optional[EpisodeMetadata]:
        """
        获取指定场景的完整元数据

        Args:
            scene_idx: 场景索引

        Returns:
            场景元数据，不存在则返回 None
        """
        return self.episodes_metadata.get(scene_idx)

    def get_all_episodes(self) -> List[EpisodeMetadata]:
        """获取所有场景（按索引排序）"""
        episodes = list(self.episodes_metadata.values())
        episodes.sort(key=lambda x: x.scene_idx)
        return episodes

    def get_style_consistency_context(self, current_idx: int, n: int = 2) -> str:
        """
        生成风格一致性上下文（增强版：使用语义检索）

        Args:
            current_idx: 当前场景索引
            n: 参考场景数量

        Returns:
            格式化的风格参考文本
        """
        # 获取前序场景的平均风格作为查询
        previous = [
            ep for ep in self.episodes_metadata.values() if ep.scene_idx < current_idx
        ]
        if not previous:
            return ""

        # 使用最近的场景作为查询基础
        recent = sorted(previous, key=lambda x: x.scene_idx, reverse=True)[:2]
        if not recent:
            return ""

        # 构建查询（结合最近场景的风格）
        query_parts = []
        for ep in recent:
            query_parts.append(f"{ep.style} style")
            if ep.visual_style.get("color_palette"):
                query_parts.append(ep.visual_style["color_palette"])

        query = " ".join(query_parts)

        # 语义检索相似且成功的场景
        similar = self.find_similar_episodes(
            query=query, top_k=n, min_quality=0.7, exclude_indices=[current_idx]
        )

        if not similar:
            return ""

        # 格式化输出
        context_parts = ["## Style Consistency Reference\n"]
        context_parts.append("Based on similar successful scenes:\n")

        for ep in similar:
            context_parts.append(
                f"\n**Scene {ep.scene_idx}** ({ep.style}, Quality: {ep.quality_score:.2f}):"
            )

            if ep.visual_style:
                visual_desc = ", ".join(
                    [f"{k}: {v}" for k, v in ep.visual_style.items()]
                )
                context_parts.append(f"  - Visual: {visual_desc}")

            if ep.audio_features:
                audio_desc = ", ".join(
                    [f"{k}: {v}" for k, v in ep.audio_features.items()]
                )
                context_parts.append(f"  - Audio: {audio_desc}")

        context_parts.append(
            "\n**Instruction**: Maintain consistency with these proven styles."
        )

        return "\n".join(context_parts)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        episodes = list(self.episodes_metadata.values())
        scores = [ep.quality_score for ep in episodes if ep.quality_score]

        from collections import Counter

        styles = [ep.style for ep in episodes]

        return {
            "total_episodes": len(episodes),
            "average_quality": sum(scores) / len(scores) if scores else 0.0,
            "max_quality": max(scores) if scores else 0.0,
            "min_quality": min(scores) if scores else 0.0,
            "style_distribution": dict(Counter(styles)),
            "high_quality_count": len([s for s in scores if s >= 0.8]),
        }

    def _create_episode_description(self, episode: EpisodeMetadata) -> str:
        """
        创建场景的文本描述（用于向量化）

        包含所有语义相关的信息：
        - 风格类型
        - 视觉特征
        - 音频特征
        - 质量反馈

        Args:
            episode: 场景元数据

        Returns:
            描述文本
        """
        parts = []

        # 基本信息
        parts.append(f"Scene {episode.scene_idx}: {episode.style} style video")
        parts.append(f"Duration: {episode.duration} seconds")

        # 视觉特征
        if episode.visual_style:
            visual_items = []
            for key, value in episode.visual_style.items():
                visual_items.append(f"{key} is {value}")
            parts.append("Visual style: " + ", ".join(visual_items))

        # 音频特征
        if episode.audio_features:
            audio_items = []
            for key, value in episode.audio_features.items():
                audio_items.append(f"{key} is {value}")
            parts.append("Audio features: " + ", ".join(audio_items))

        # 生成参数（部分关键信息）
        if episode.generation_params:
            if "prompt" in episode.generation_params:
                parts.append(f"Prompt: {episode.generation_params['prompt'][:200]}")

        # 质量评估
        if episode.quality_score:
            parts.append(f"Quality score: {episode.quality_score:.2f}")
        if episode.feedback:
            parts.append(f"Feedback: {episode.feedback[:200]}")

        return " | ".join(parts)

    def _save_metadata(self):
        """保存完整元数据到 JSON"""
        try:
            data = [ep.to_dict() for ep in self.episodes_metadata.values()]

            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

        except Exception as e:
            self.logger.error(f"❌ Failed to save metadata: {e}")

    def _load_metadata(self):
        """从 JSON 加载完整元数据"""
        if not self.metadata_file.exists():
            return

        try:
            with open(self.metadata_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            for item in data:
                episode = EpisodeMetadata.from_dict(item)
                self.episodes_metadata[episode.scene_idx] = episode

            self.logger.info(
                f"✅ Loaded {len(self.episodes_metadata)} episodes from disk"
            )

        except Exception as e:
            self.logger.warning(f"⚠️  Failed to load metadata: {e}")
            self.episodes_metadata = {}

    def clear(self):
        """清空所有记忆（谨慎使用）"""
        try:
            # 清空向量数据库
            all_ids = [f"episode_{idx}" for idx in self.episodes_metadata.keys()]
            if all_ids:
                self.vector_db.delete(ids=all_ids)

            # 清空元数据
            self.episodes_metadata = {}
            if self.metadata_file.exists():
                self.metadata_file.unlink()

            self.logger.info("🗑️  All episodes cleared")

        except Exception as e:
            self.logger.error(f"❌ Failed to clear episodes: {e}")

    def __len__(self):
        """返回记忆的场景数量"""
        return len(self.episodes_metadata)

    def __repr__(self):
        stats = self.get_stats()
        return (
            f"VectorEpisodeMemory("
            f"episodes={len(self.episodes_metadata)}, "
            f"avg_quality={stats['average_quality']:.2f})"
        )
