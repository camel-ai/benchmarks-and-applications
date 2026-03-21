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
Procedural Memory - （）
""，""
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
from collections import defaultdict
from datetime import datetime


@dataclass
class ToolCallRecord:
    """"""

    tool_name: str  # "sora", "qwen_tts", "manim", "nano_banana"
    task_type: str  # "video_generation", "audio_generation", "math_visualization"
    input_params: Dict[str, Any]  #
    output_path: Optional[str] = None  #
    success: bool = True  #
    execution_time: float = 0.0  # （）
    error_message: Optional[str] = None  #
    quality_score: Optional[float] = None  # （0.0-1.0）
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        """"""
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "ToolCallRecord":
        """"""
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


@dataclass
class PlanningStrategy:
    """"""

    strategy_id: str  #
    high_plan: List[Dict]  #
    low_plans: List[Dict]  #
    paper_domain: str  # （math, biology, physics, etc.）
    final_quality: float  # （0.0-1.0）
    iteration_count: int  #
    success: bool  #
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        """"""
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "PlanningStrategy":
        """"""
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


class ProceduralMemory:
    """
    ：

    ：
    1. （、、）
    2.
    3.
    4.
    5.
    """

    def __init__(self, storage_path: Path):
        """
        Procedural Memory

        Args:
            storage_path: （: output/logs/hmm_memory/procedural）
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        #
        self.tool_history: List[ToolCallRecord] = []

        #
        self.planning_history: List[PlanningStrategy] = []

        # （）
        self.tool_stats = defaultdict(
            lambda: {
                "total_calls": 0,
                "success_count": 0,
                "failed_count": 0,
                "avg_time": 0.0,
                "success_rate": 0.0,
                "avg_quality": 0.0,
            }
        )

        self.tool_file = self.storage_path / "tool_history.json"
        self.planning_file = self.storage_path / "planning_history.json"
        self.stats_file = self.storage_path / "tool_stats.json"

        #
        self._load()

    def record_tool_call(self, record: ToolCallRecord):
        """


        Args:
            record:
        """
        self.tool_history.append(record)

        #
        stats = self.tool_stats[record.tool_name]
        stats["total_calls"] += 1

        if record.success:
            stats["success_count"] += 1
        else:
            stats["failed_count"] += 1

        #
        prev_avg_time = stats["avg_time"]
        n = stats["total_calls"]
        stats["avg_time"] = (prev_avg_time * (n - 1) + record.execution_time) / n

        #
        stats["success_rate"] = stats["success_count"] / stats["total_calls"]

        # （）
        if record.success and record.quality_score is not None:
            successful_with_score = [
                r
                for r in self.tool_history
                if r.tool_name == record.tool_name
                and r.success
                and r.quality_score is not None
            ]
            stats["avg_quality"] = sum(
                r.quality_score for r in successful_with_score
            ) / len(successful_with_score)

        self._save()

    def get_best_tool_params(
        self, tool_name: str, task_type: Optional[str] = None, min_quality: float = 0.8
    ) -> Optional[Dict]:
        """
        （）

        Args:
            tool_name:
            task_type: （）
            min_quality:

        Returns:
            ，None
        """
        #
        successful_calls = [
            r
            for r in self.tool_history
            if r.tool_name == tool_name
            and r.success
            and r.quality_score is not None
            and r.quality_score >= min_quality
            and (task_type is None or r.task_type == task_type)
        ]

        if not successful_calls:
            return None

        #
        best_call = max(successful_calls, key=lambda x: x.quality_score or 0)
        return best_call.input_params.copy()

    def recommend_tool_for_task(self, task_description: str) -> str:
        """


        Args:
            task_description: （，）

        Returns:

        """
        if not self.tool_stats:
            # ，
            if "math" in task_description.lower():
                return "manim"
            elif "molecule" in task_description.lower():
                return "pymol"
            else:
                return "sora"

        #
        scored_tools = []
        for tool_name, stats in self.tool_stats.items():
            if stats["total_calls"] == 0:
                continue

            #  =  * 0.5 +  * 0.5
            score = stats["success_rate"] * 0.5 + stats["avg_quality"] * 0.5
            scored_tools.append((tool_name, score))

        if not scored_tools:
            return "sora"

        #
        best_tool = max(scored_tools, key=lambda x: x[1])
        return best_tool[0]

    def record_planning_strategy(self, strategy: PlanningStrategy):
        """


        Args:
            strategy:
        """
        self.planning_history.append(strategy)
        self._save()

    def get_similar_successful_plan(
        self, paper_domain: str, min_quality: float = 0.8
    ) -> Optional[PlanningStrategy]:
        """


        Args:
            paper_domain:
            min_quality:

        Returns:
            ，None
        """
        #
        successful = [
            p
            for p in self.planning_history
            if p.success
            and p.final_quality >= min_quality
            and p.paper_domain.lower() == paper_domain.lower()
        ]

        if not successful:
            return None

        #
        return max(successful, key=lambda x: x.final_quality)

    def get_tool_performance_report(self) -> Dict[str, Any]:
        """"""
        report = {"total_tool_calls": len(self.tool_history), "tools": {}}

        for tool_name, stats in self.tool_stats.items():
            report["tools"][tool_name] = {
                "total_calls": stats["total_calls"],
                "success_rate": f"{stats['success_rate'] * 100:.1f}%",
                "avg_execution_time": f"{stats['avg_time']:.2f}s",
                "avg_quality": f"{stats['avg_quality']:.2f}",
            }

        return report

    def get_planning_performance_report(self) -> Dict[str, Any]:
        """"""
        if not self.planning_history:
            return {"total_strategies": 0}

        successful = [p for p in self.planning_history if p.success]

        return {
            "total_strategies": len(self.planning_history),
            "successful_count": len(successful),
            "success_rate": f"{len(successful) / len(self.planning_history) * 100:.1f}%",
            "avg_quality": f"{sum(p.final_quality for p in successful) / len(successful):.2f}"
            if successful
            else "N/A",
            "avg_iterations": f"{sum(p.iteration_count for p in self.planning_history) / len(self.planning_history):.1f}",
        }

    def _save(self):
        """"""
        #
        with open(self.tool_file, "w", encoding="utf-8") as f:
            json.dump(
                [r.to_dict() for r in self.tool_history],
                f,
                indent=2,
                ensure_ascii=False,
            )

        #
        with open(self.planning_file, "w", encoding="utf-8") as f:
            json.dump(
                [s.to_dict() for s in self.planning_history],
                f,
                indent=2,
                ensure_ascii=False,
            )

        #
        with open(self.stats_file, "w", encoding="utf-8") as f:
            json.dump(dict(self.tool_stats), f, indent=2)

    def _load(self):
        """"""
        #
        if self.tool_file.exists():
            try:
                with open(self.tool_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.tool_history = [ToolCallRecord.from_dict(item) for item in data]
            except Exception as e:
                print(f"Warning: Failed to load tool history: {e}")

        #
        if self.planning_file.exists():
            try:
                with open(self.planning_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.planning_history = [
                    PlanningStrategy.from_dict(item) for item in data
                ]
            except Exception as e:
                print(f"Warning: Failed to load planning history: {e}")

        #
        if self.stats_file.exists():
            try:
                with open(self.stats_file, "r", encoding="utf-8") as f:
                    stats_data = json.load(f)
                self.tool_stats = defaultdict(
                    lambda: {
                        "total_calls": 0,
                        "success_count": 0,
                        "failed_count": 0,
                        "avg_time": 0.0,
                        "success_rate": 0.0,
                        "avg_quality": 0.0,
                    },
                    stats_data,
                )
            except Exception as e:
                print(f"Warning: Failed to load tool stats: {e}")

    def clear(self):
        """（）"""
        self.tool_history = []
        self.planning_history = []
        self.tool_stats = defaultdict(
            lambda: {
                "total_calls": 0,
                "success_count": 0,
                "failed_count": 0,
                "avg_time": 0.0,
                "success_rate": 0.0,
                "avg_quality": 0.0,
            }
        )

        for f in [self.tool_file, self.planning_file, self.stats_file]:
            if f.exists():
                f.unlink()

    def __repr__(self):
        return (
            f"ProceduralMemory("
            f"tool_calls={len(self.tool_history)}, "
            f"strategies={len(self.planning_history)})"
        )
