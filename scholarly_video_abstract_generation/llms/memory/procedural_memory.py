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
Procedural Memory - 程序性记忆（工具调用和策略学习）
记录"如何做"的知识，而非"是什么"的知识
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
from collections import defaultdict
from datetime import datetime


@dataclass
class ToolCallRecord:
    """工具调用记录"""

    tool_name: str  # "sora", "qwen_tts", "manim", "nano_banana"
    task_type: str  # "video_generation", "audio_generation", "math_visualization"
    input_params: Dict[str, Any]  # 输入参数
    output_path: Optional[str] = None  # 输出文件路径
    success: bool = True  # 是否成功
    execution_time: float = 0.0  # 执行时间（秒）
    error_message: Optional[str] = None  # 错误信息
    quality_score: Optional[float] = None  # 质量评分（0.0-1.0）
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        """转换为可序列化的字典"""
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "ToolCallRecord":
        """从字典恢复对象"""
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


@dataclass
class PlanningStrategy:
    """规划策略记录"""

    strategy_id: str  # 唯一标识符
    high_plan: List[Dict]  # 高层规划
    low_plans: List[Dict]  # 低层规划
    paper_domain: str  # 论文领域（math, biology, physics, etc.）
    final_quality: float  # 最终质量分数（0.0-1.0）
    iteration_count: int  # 迭代次数
    success: bool  # 是否成功完成
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        """转换为可序列化的字典"""
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "PlanningStrategy":
        """从字典恢复对象"""
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


class ProceduralMemory:
    """
    程序性记忆：学习工具调用模式和规划策略

    功能：
    1. 记录所有工具调用（参数、结果、耗时）
    2. 统计工具成功率和平均性能
    3. 推荐最佳工具参数
    4. 记录成功的规划策略
    5. 基于历史数据优化决策
    """

    def __init__(self, storage_path: Path):
        """
        初始化Procedural Memory

        Args:
            storage_path: 存储路径（例如: output/logs/hmm_memory/procedural）
        """
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        # 工具调用历史
        self.tool_history: List[ToolCallRecord] = []

        # 规划策略历史
        self.planning_history: List[PlanningStrategy] = []

        # 工具统计信息（动态计算）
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

        # 加载已有记忆
        self._load()

    def record_tool_call(self, record: ToolCallRecord):
        """
        记录工具调用

        Args:
            record: 工具调用记录
        """
        self.tool_history.append(record)

        # 更新统计
        stats = self.tool_stats[record.tool_name]
        stats["total_calls"] += 1

        if record.success:
            stats["success_count"] += 1
        else:
            stats["failed_count"] += 1

        # 计算移动平均时间
        prev_avg_time = stats["avg_time"]
        n = stats["total_calls"]
        stats["avg_time"] = (prev_avg_time * (n - 1) + record.execution_time) / n

        # 计算成功率
        stats["success_rate"] = stats["success_count"] / stats["total_calls"]

        # 计算平均质量（仅成功的调用）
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
        获取最佳工具参数（基于历史成功记录）

        Args:
            tool_name: 工具名称
            task_type: 任务类型（可选）
            min_quality: 最低质量要求

        Returns:
            最佳参数字典，如果没有符合条件的记录则返回None
        """
        # 筛选符合条件的调用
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

        # 返回质量最高的调用参数
        best_call = max(successful_calls, key=lambda x: x.quality_score or 0)
        return best_call.input_params.copy()

    def recommend_tool_for_task(self, task_description: str) -> str:
        """
        基于历史成功率推荐工具

        Args:
            task_description: 任务描述（简化版，实际可结合语义匹配）

        Returns:
            推荐的工具名称
        """
        if not self.tool_stats:
            # 如果没有历史数据，返回默认推荐
            if "math" in task_description.lower():
                return "manim"
            elif "molecule" in task_description.lower():
                return "pymol"
            else:
                return "sora"

        # 基于成功率和质量综合评分
        scored_tools = []
        for tool_name, stats in self.tool_stats.items():
            if stats["total_calls"] == 0:
                continue

            # 综合评分 = 成功率 * 0.5 + 平均质量 * 0.5
            score = stats["success_rate"] * 0.5 + stats["avg_quality"] * 0.5
            scored_tools.append((tool_name, score))

        if not scored_tools:
            return "sora"

        # 返回得分最高的工具
        best_tool = max(scored_tools, key=lambda x: x[1])
        return best_tool[0]

    def record_planning_strategy(self, strategy: PlanningStrategy):
        """
        记录规划策略

        Args:
            strategy: 规划策略记录
        """
        self.planning_history.append(strategy)
        self._save()

    def get_similar_successful_plan(
        self, paper_domain: str, min_quality: float = 0.8
    ) -> Optional[PlanningStrategy]:
        """
        查找相似的成功规划策略

        Args:
            paper_domain: 论文领域
            min_quality: 最低质量要求

        Returns:
            成功的规划策略，如果没有则返回None
        """
        # 筛选符合条件的策略
        successful = [
            p
            for p in self.planning_history
            if p.success
            and p.final_quality >= min_quality
            and p.paper_domain.lower() == paper_domain.lower()
        ]

        if not successful:
            return None

        # 返回质量最高的策略
        return max(successful, key=lambda x: x.final_quality)

    def get_tool_performance_report(self) -> Dict[str, Any]:
        """生成工具性能报告"""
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
        """生成规划性能报告"""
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
        """持久化到磁盘"""
        # 保存工具历史
        with open(self.tool_file, "w", encoding="utf-8") as f:
            json.dump(
                [r.to_dict() for r in self.tool_history],
                f,
                indent=2,
                ensure_ascii=False,
            )

        # 保存规划历史
        with open(self.planning_file, "w", encoding="utf-8") as f:
            json.dump(
                [s.to_dict() for s in self.planning_history],
                f,
                indent=2,
                ensure_ascii=False,
            )

        # 保存统计信息
        with open(self.stats_file, "w", encoding="utf-8") as f:
            json.dump(dict(self.tool_stats), f, indent=2)

    def _load(self):
        """从磁盘加载"""
        # 加载工具历史
        if self.tool_file.exists():
            try:
                with open(self.tool_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.tool_history = [ToolCallRecord.from_dict(item) for item in data]
            except Exception as e:
                print(f"Warning: Failed to load tool history: {e}")

        # 加载规划历史
        if self.planning_file.exists():
            try:
                with open(self.planning_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.planning_history = [
                    PlanningStrategy.from_dict(item) for item in data
                ]
            except Exception as e:
                print(f"Warning: Failed to load planning history: {e}")

        # 加载统计信息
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
        """清空所有记忆（谨慎使用）"""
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
