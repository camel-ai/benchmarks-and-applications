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
Vector Episode Memory -

 CAMEL  VectorDBMemory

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


    :
    1.
    2.
    3.
    4.
    5.  JSON （）

    :
    - ，""
    - ，""
    -
    """

    def __init__(
        self,
        storage_path: Path,
        embedding_model: str = "all-MiniLM-L6-v2",
        logger: Optional[logging.Logger] = None,
    ):
        """


        Args:
            storage_path:
            embedding_model: （SentenceTransformer）
            logger:
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)

        #
        try:
            self.embedding = SentenceTransformerEncoder(model_name=embedding_model)
            self.logger.info(f"✅ Embedding model loaded: {embedding_model}")
        except Exception as e:
            self.logger.error(f"❌ Failed to load embedding model: {e}")
            raise

        #
        try:
            self.vector_db = ChromaStorage(
                vector_dim=384,  # all-MiniLM-L6-v2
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

        # JSON （）
        self.metadata_file = self.storage_path / "episodes.json"
        self.episodes_metadata: Dict[int, EpisodeMetadata] = {}  # scene_idx -> metadata

        #
        self._load_metadata()

    def add_episode(self, episode: EpisodeMetadata):
        """
        （）

        Args:
            episode:
        """
        try:
            # 1. （）
            description = self._create_episode_description(episode)

            # 2.
            embedding = self.embedding.embed(description)

            # 3.  VectorRecord
            record = VectorRecord(
                id=f"episode_{episode.scene_idx}",
                vector=embedding,
                payload={
                    "scene_idx": episode.scene_idx,
                    "style": episode.style,
                    "duration": episode.duration,
                    "quality_score": episode.quality_score or 0.0,
                    "timestamp": episode.timestamp.isoformat(),
                    # （）
                    "color_palette": episode.visual_style.get("color_palette", ""),
                    "composition": episode.visual_style.get("composition", ""),
                    "voice": episode.audio_features.get("voice", ""),
                },
            )

            # 4.
            self.vector_db.add([record])

            # 5.  JSON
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


        Args:
            query: （、）
            top_k:
            min_quality:
            exclude_indices: （）

        Returns:
            （）
        """
        try:
            # 1.
            query_embedding = self.embedding.embed(query)

            # 2. （，）
            query_obj = VectorDBQuery(
                query_vector=query_embedding,
                top_k=top_k * 3,  # ，
            )

            results = self.vector_db.query(query_obj)

            # 3.
            similar_episodes = []
            for result in results:
                payload = result.record.payload or {}
                scene_idx = payload.get("scene_idx")

                #
                if scene_idx is None:
                    continue
                if exclude_indices and scene_idx in exclude_indices:
                    continue
                if payload.get("quality_score", 0) < min_quality:
                    continue

                #
                if scene_idx in self.episodes_metadata:
                    episode = self.episodes_metadata[scene_idx]
                    similar_episodes.append((episode, result.similarity))

            # 4.  top_k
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
        （）

        Args:
            style: （"Professional", "Slides", ）
            top_k:
            min_quality:

        Returns:

        """
        query = f"Generate a {style} style video scene"
        return self.find_similar_episodes(query, top_k, min_quality)

    def get_best_episodes(
        self, top_k: int = 5, min_quality: float = 0.8
    ) -> List[EpisodeMetadata]:
        """
        （）

        Args:
            top_k:
            min_quality:

        Returns:
            （）
        """
        #
        high_quality = [
            ep
            for ep in self.episodes_metadata.values()
            if ep.quality_score and ep.quality_score >= min_quality
        ]

        #
        high_quality.sort(key=lambda x: x.quality_score or 0, reverse=True)

        return high_quality[:top_k]

    def get_episode(self, scene_idx: int) -> Optional[EpisodeMetadata]:
        """


        Args:
            scene_idx:

        Returns:
            ， None
        """
        return self.episodes_metadata.get(scene_idx)

    def get_all_episodes(self) -> List[EpisodeMetadata]:
        """（）"""
        episodes = list(self.episodes_metadata.values())
        episodes.sort(key=lambda x: x.scene_idx)
        return episodes

    def get_style_consistency_context(self, current_idx: int, n: int = 2) -> str:
        """
        （：）

        Args:
            current_idx:
            n:

        Returns:

        """
        #
        previous = [
            ep for ep in self.episodes_metadata.values() if ep.scene_idx < current_idx
        ]
        if not previous:
            return ""

        #
        recent = sorted(previous, key=lambda x: x.scene_idx, reverse=True)[:2]
        if not recent:
            return ""

        # （）
        query_parts = []
        for ep in recent:
            query_parts.append(f"{ep.style} style")
            if ep.visual_style.get("color_palette"):
                query_parts.append(ep.visual_style["color_palette"])

        query = " ".join(query_parts)

        #
        similar = self.find_similar_episodes(
            query=query, top_k=n, min_quality=0.7, exclude_indices=[current_idx]
        )

        if not similar:
            return ""

        #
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
        """"""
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
        （）

        ：
        -
        -
        -
        -

        Args:
            episode:

        Returns:

        """
        parts = []

        #
        parts.append(f"Scene {episode.scene_idx}: {episode.style} style video")
        parts.append(f"Duration: {episode.duration} seconds")

        #
        if episode.visual_style:
            visual_items = []
            for key, value in episode.visual_style.items():
                visual_items.append(f"{key} is {value}")
            parts.append("Visual style: " + ", ".join(visual_items))

        #
        if episode.audio_features:
            audio_items = []
            for key, value in episode.audio_features.items():
                audio_items.append(f"{key} is {value}")
            parts.append("Audio features: " + ", ".join(audio_items))

        # （）
        if episode.generation_params:
            if "prompt" in episode.generation_params:
                parts.append(f"Prompt: {episode.generation_params['prompt'][:200]}")

        #
        if episode.quality_score:
            parts.append(f"Quality score: {episode.quality_score:.2f}")
        if episode.feedback:
            parts.append(f"Feedback: {episode.feedback[:200]}")

        return " | ".join(parts)

    def _save_metadata(self):
        """JSON"""
        try:
            data = [ep.to_dict() for ep in self.episodes_metadata.values()]

            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

        except Exception as e:
            self.logger.error(f"❌ Failed to save metadata: {e}")

    def _load_metadata(self):
        """JSON"""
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
        """（）"""
        try:
            #
            all_ids = [f"episode_{idx}" for idx in self.episodes_metadata.keys()]
            if all_ids:
                self.vector_db.delete(ids=all_ids)

            #
            self.episodes_metadata = {}
            if self.metadata_file.exists():
                self.metadata_file.unlink()

            self.logger.info("🗑️  All episodes cleared")

        except Exception as e:
            self.logger.error(f"❌ Failed to clear episodes: {e}")

    def __len__(self):
        """"""
        return len(self.episodes_metadata)

    def __repr__(self):
        stats = self.get_stats()
        return (
            f"VectorEpisodeMemory("
            f"episodes={len(self.episodes_metadata)}, "
            f"avg_quality={stats['average_quality']:.2f})"
        )
