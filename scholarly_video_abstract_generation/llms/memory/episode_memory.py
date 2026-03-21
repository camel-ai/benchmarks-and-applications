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
Episode Memory -
(Episode)、
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional
from pathlib import Path
import json
from datetime import datetime


@dataclass
class EpisodeMetadata:
    """


    ，：
    - ：、、
    - ：、、
    - ：、、
    - ：、prompt、seed
    - ：
    - ：
    """

    #
    scene_idx: int
    timestamp: datetime
    style: str  # "Professional", "General Video", "Slides", etc.
    duration: float  # （）

    # （）
    visual_style: Dict[str, Any] = field(default_factory=dict)
    # : {
    #     "color_palette": "warm",
    #     "composition": "centered",
    #     "lighting": "soft",
    #     "motion": "slow"
    # }

    #
    audio_features: Dict[str, Any] = field(default_factory=dict)
    # : {
    #     "voice": "alloy",
    #     "speed": 1.0,
    #     "pitch": 0,
    #     "volume": 0.8
    # }

    # （）
    generation_params: Dict[str, Any] = field(default_factory=dict)
    # : {
    #     "model": "sora",
    #     "prompt": "A neural network visualization...",
    #     "seed": 42,
    #     "temperature": 0.7
    # }

    #
    quality_score: Optional[float] = None  # 0.0-1.0
    feedback: Optional[str] = None  #

    #
    video_path: Optional[Path] = None
    audio_path: Optional[Path] = None

    def to_dict(self) -> Dict:
        """"""
        data = asdict(self)
        #
        data["timestamp"] = self.timestamp.isoformat()
        data["video_path"] = str(self.video_path) if self.video_path else None
        data["audio_path"] = str(self.audio_path) if self.audio_path else None
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "EpisodeMetadata":
        """"""
        #
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        data["video_path"] = Path(data["video_path"]) if data["video_path"] else None
        data["audio_path"] = Path(data["audio_path"]) if data["audio_path"] else None
        return cls(**data)

    def summary(self) -> str:
        """"""
        return (
            f"Scene {self.scene_idx}: {self.style} "
            f"({self.duration:.1f}s, quality={self.quality_score or 0:.2f})"
        )


class EpisodeMemory:
    """


    ：
    1.
    2.
    3.
    4.
    5.
    """

    def __init__(self, storage_path: Path):
        """
        Episode Memory

        Args:
            storage_path: （: output/logs/hmm_memory/episodes）
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.episodes: List[EpisodeMetadata] = []
        self.episode_file = self.storage_path / "episodes.json"

        #
        self._load_episodes()

    @staticmethod
    def _get_ep_attr(ep, attr: str, default=None):
        """Helper to get attribute from episode (dict or object)"""
        if isinstance(ep, dict):
            return ep.get(attr, default)
        return getattr(ep, attr, default)

    def add_episode(self, episode: EpisodeMetadata):
        """


        Args:
            episode:
        """
        self.episodes.append(episode)
        self._save_episodes()

    def get_episode(self, scene_idx: int) -> Optional[EpisodeMetadata]:
        """


        Args:
            scene_idx:

        Returns:
            ，None
        """
        for ep in self.episodes:
            ep_scene_idx = ep.get("scene_idx") if isinstance(ep, dict) else ep.scene_idx
            if ep_scene_idx == scene_idx:
                return ep
        return None

    def get_previous_episodes(
        self, current_idx: int, n: int = 3
    ) -> List[EpisodeMetadata]:
        """
        N（）

        Args:
            current_idx:
            n:

        Returns:
            N（）
        """
        # Handle both dict and object types
        previous = []
        for ep in self.episodes:
            scene_idx = ep.get("scene_idx") if isinstance(ep, dict) else ep.scene_idx
            if scene_idx < current_idx:
                previous.append(ep)

        # Sort by scene_idx
        def get_scene_idx(ep):
            return ep.get("scene_idx") if isinstance(ep, dict) else ep.scene_idx

        return sorted(previous, key=get_scene_idx, reverse=True)[:n]

    def get_all_episodes(self) -> List[EpisodeMetadata]:
        """"""
        return self.episodes.copy()

    def get_style_consistency_context(self, current_idx: int, n: int = 2) -> str:
        """
        （prompt）

        Args:
            current_idx:
            n:

        Returns:

        """
        previous = self.get_previous_episodes(current_idx, n=n)

        if not previous:
            return ""

        context_parts = ["## Previous Scenes' Style Reference\n"]
        context_parts.append("To maintain visual consistency, please reference:\n")

        for ep in previous:
            scene_idx = self._get_ep_attr(ep, "scene_idx", "N/A")
            style = self._get_ep_attr(ep, "style", "Unknown")
            context_parts.append(f"\n**Scene {scene_idx}** ({style}):")

            #
            visual_style = self._get_ep_attr(ep, "visual_style", {})
            if visual_style:
                visual_desc = ", ".join([f"{k}: {v}" for k, v in visual_style.items()])
                context_parts.append(f"  - Visual: {visual_desc}")

            #
            audio_features = self._get_ep_attr(ep, "audio_features", {})
            if audio_features:
                audio_desc = ", ".join([f"{k}: {v}" for k, v in audio_features.items()])
                context_parts.append(f"  - Audio: {audio_desc}")

            #
            quality_score = self._get_ep_attr(ep, "quality_score")
            if quality_score:
                context_parts.append(f"  - Quality: {quality_score:.2f}/1.0")

        context_parts.append(
            "\n**Instruction**: Please maintain consistency with the above styles."
        )

        return "\n".join(context_parts)

    def get_successful_patterns(self, threshold: float = 0.8) -> List[Dict]:
        """
        （）

        Args:
            threshold: （0.8）

        Returns:
            ，style、params、score
        """
        successful = []
        for ep in self.episodes:
            quality_score = self._get_ep_attr(ep, "quality_score")
            if quality_score and quality_score >= threshold:
                generation_params = self._get_ep_attr(ep, "generation_params", {})
                visual_style = self._get_ep_attr(ep, "visual_style", {})
                audio_features = self._get_ep_attr(ep, "audio_features", {})

                successful.append(
                    {
                        "scene_idx": self._get_ep_attr(ep, "scene_idx", 0),
                        "style": self._get_ep_attr(ep, "style", "Unknown"),
                        "params": generation_params.copy()
                        if isinstance(generation_params, dict)
                        else {},
                        "visual": visual_style.copy()
                        if isinstance(visual_style, dict)
                        else {},
                        "audio": audio_features.copy()
                        if isinstance(audio_features, dict)
                        else {},
                        "score": quality_score,
                    }
                )

        #
        return sorted(successful, key=lambda x: x["score"], reverse=True)

    def get_average_quality(self) -> float:
        """"""
        scores = []
        for ep in self.episodes:
            quality_score = self._get_ep_attr(ep, "quality_score")
            if quality_score:
                scores.append(quality_score)
        return sum(scores) / len(scores) if scores else 0.0

    def get_style_distribution(self) -> Dict[str, int]:
        """"""
        from collections import Counter

        styles = [self._get_ep_attr(ep, "style", "Unknown") for ep in self.episodes]
        return dict(Counter(styles))

    def export_report(self) -> Dict[str, Any]:
        """"""
        return {
            "total_episodes": len(self.episodes),
            "average_quality": self.get_average_quality(),
            "style_distribution": self.get_style_distribution(),
            "successful_patterns_count": len(self.get_successful_patterns()),
            "episodes": [
                ep.summary()
                if hasattr(ep, "summary")
                else (ep if isinstance(ep, dict) else str(ep))
                for ep in self.episodes
            ],
        }

    def _save_episodes(self):
        """"""
        data = []
        for ep in self.episodes:
            if isinstance(ep, dict):
                data.append(ep)
            elif hasattr(ep, "to_dict"):
                data.append(ep.to_dict())
            else:
                # Fallback: convert to dict if possible
                data.append(dict(ep))

        with open(self.episode_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _load_episodes(self):
        """"""
        if not self.episode_file.exists():
            return

        try:
            with open(self.episode_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.episodes = [EpisodeMetadata.from_dict(item) for item in data]
        except Exception as e:
            print(f"Warning: Failed to load episodes: {e}")
            self.episodes = []

    def clear(self):
        """（）"""
        self.episodes = []
        if self.episode_file.exists():
            self.episode_file.unlink()

    def __len__(self):
        """"""
        return len(self.episodes)

    def __repr__(self):
        return f"EpisodeMemory(episodes={len(self.episodes)}, avg_quality={self.get_average_quality():.2f})"
