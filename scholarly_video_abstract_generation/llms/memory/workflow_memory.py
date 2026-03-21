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
Workflow Memory - 工作流记忆管理

基于 CAMEL 技术报告的 WorkflowMemoryManager 实现
为重复任务记录解决策略，支持基于语义标签的快速检索
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime
import json
import re
import logging

from llms.memory.procedural_memory import ToolCallRecord


class VideoGenerationWorkflow(BaseModel):
    """
    视频生成工作流总结

    基于 CAMEL WorkflowSummary 结构：
    - Agent title（角色身份）
    - Task title（任务标题）
    - Task description（任务描述）
    - Ordered steps（有序步骤）
    - Tools used with reasoning（工具使用及原因）
    - Failure and recovery strategies（失败和恢复策略）
    - Semantic tags（语义标签）
    """

    agent_title: str = Field(description="Agent 角色，如 'Scene Generator', 'Planner'")
    task_title: str = Field(description="任务标题")
    task_description: str = Field(description="任务描述")
    ordered_steps: List[str] = Field(default_factory=list, description="有序的执行步骤")
    tools_used: Dict[str, str] = Field(
        default_factory=dict, description="工具名称 -> 使用原因"
    )
    failure_strategies: Dict[str, str] = Field(
        default_factory=dict, description="失败类型 -> 恢复策略"
    )
    semantic_tags: List[str] = Field(
        default_factory=list, description="语义标签（用于检索）"
    )

    # Paper2Video 特定字段
    scene_idx: int = Field(description="场景索引")
    style: str = Field(description="生成风格")
    paper_domain: str = Field(default="Unknown", description="论文领域")
    quality_score: float = Field(description="最终质量分数")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    def to_markdown(self) -> str:
        """转换为 Markdown 格式（CAMEL WorkflowMemoryManager 的标准格式）"""
        md = f"""# {self.task_title}

**Agent**: {self.agent_title}
**Scene**: {self.scene_idx}
**Style**: {self.style}
**Quality Score**: {self.quality_score:.2f}
**Domain**: {self.paper_domain}
**Timestamp**: {self.timestamp}

## Task Description

{self.task_description}

## Ordered Steps

"""
        for i, step in enumerate(self.ordered_steps, 1):
            md += f"{i}. {step}\n"

        md += "\n## Tools Used\n\n"
        for tool, reason in self.tools_used.items():
            md += f"- **{tool}**: {reason}\n"

        if self.failure_strategies:
            md += "\n## Failure & Recovery Strategies\n\n"
            for failure, recovery in self.failure_strategies.items():
                md += f"- **{failure}**: {recovery}\n"

        md += "\n## Semantic Tags\n\n"
        md += ", ".join(self.semantic_tags)

        md += "\n"
        return md


class EnhancedWorkflowMemory:
    """
    增强的工作流记忆管理器

    核心功能:
    1. 记录完整的场景生成工作流
    2. 生成结构化的 WorkflowSummary
    3. 保存为 Markdown 文件（按 agent_title 组织）
    4. 基于语义标签快速检索相似工作流
    5. 支持跨会话复用成功策略

    存储结构:
    ```
    workflows/
    ├── Scene_Generator/
    │   ├── scene_1_Professional.md
    │   ├── scene_2_Slides.md
    │   └── ...
    ├── Planner/
    │   └── ...
    └── index.json  # 索引文件
    ```
    """

    def __init__(self, storage_path: Path, logger: Optional[logging.Logger] = None):
        """
        初始化工作流记忆

        Args:
            storage_path: 存储路径
            logger: 日志记录器
        """
        self.storage_path = Path(storage_path) / "workflows"
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)

        # 工作流索引（用于快速检索）
        self.index_file = self.storage_path / "index.json"
        self.workflow_index: List[Dict[str, Any]] = []

        # 加载索引
        self._load_index()

        self.logger.info(f"✅ WorkflowMemory initialized at: {self.storage_path}")

    def record_scene_workflow(
        self,
        scene_idx: int,
        style: str,
        low_plan: Dict[str, Any],
        tool_calls: List[ToolCallRecord],
        final_quality: float,
        reflection_feedback: Optional[str] = None,
        paper_domain: str = "Unknown",
    ):
        """
        记录场景生成的完整工作流

        Args:
            scene_idx: 场景索引
            style: 生成风格
            low_plan: 低层规划字典
            tool_calls: 工具调用记录列表
            final_quality: 最终质量分数
            reflection_feedback: 反思反馈（可选）
            paper_domain: 论文领域
        """
        try:
            # 1. 构建有序步骤
            ordered_steps = [
                "1. High-level planning: Determine scene description and content points",
                "2. Low-level planning: Select generation style and parameters",
            ]

            step_num = 3
            for call in tool_calls:
                ordered_steps.append(
                    f"{step_num}. Use {call.tool_name} for {call.task_type}"
                )
                step_num += 1

            if reflection_feedback:
                ordered_steps.append(
                    f"{step_num}. Reflection: {reflection_feedback[:100]}"
                )

            # 2. 提取工具使用原因
            tools_used = {}
            for call in tool_calls:
                reason = f"For {call.task_type}"
                if call.input_params:
                    # 提取关键参数
                    key_params = {
                        k: v
                        for k, v in call.input_params.items()
                        if k in ["prompt", "style", "duration"]
                    }
                    if key_params:
                        reason += f", params: {key_params}"
                tools_used[call.tool_name] = reason

            # 3. 提取失败策略
            failure_strategies = {}
            for call in tool_calls:
                if not call.success:
                    failure_strategies[call.tool_name] = (
                        "Retry up to 3 times with adjusted parameters"
                    )

            # 4. 生成语义标签
            semantic_tags = [
                style,
                f"quality_{int(final_quality * 10)}",  # quality_9, quality_8, etc.
                f"scene_{scene_idx}",
                paper_domain.lower().replace(" ", "_"),
            ]

            # 从工具调用中提取额外标签
            for call in tool_calls:
                semantic_tags.append(call.tool_name)
                if call.task_type:
                    semantic_tags.append(call.task_type.replace(" ", "_"))

            # 去重
            semantic_tags = list(set(semantic_tags))

            # 5. 创建工作流对象
            workflow = VideoGenerationWorkflow(
                agent_title="Scene Generator",
                task_title=f"Generate Scene {scene_idx} - {style}",
                task_description=f"Generate a {style} style video scene for {paper_domain} domain paper",
                ordered_steps=ordered_steps,
                tools_used=tools_used,
                failure_strategies=failure_strategies,
                semantic_tags=semantic_tags,
                scene_idx=scene_idx,
                style=style,
                paper_domain=paper_domain,
                quality_score=final_quality,
            )

            # 6. 保存工作流
            self._save_workflow(workflow)

            self.logger.info(
                f"✅ Workflow recorded: Scene {scene_idx} ({style}, quality={final_quality:.2f})"
            )

        except Exception as e:
            self.logger.error(
                f"❌ Failed to record workflow for scene {scene_idx}: {e}"
            )

    def find_similar_workflow(
        self,
        query: str = "",
        semantic_tags: Optional[List[str]] = None,
        min_quality: float = 0.7,
        top_k: int = 3,
    ) -> List[VideoGenerationWorkflow]:
        """
        基于语义标签查找相似工作流

        Args:
            query: 查询文本（用于关键词匹配）
            semantic_tags: 语义标签列表（用于精确匹配）
            min_quality: 最低质量阈值
            top_k: 返回数量

        Returns:
            相似工作流列表（按匹配度降序）
        """
        try:
            matches = []

            for workflow_info in self.workflow_index:
                # 1. 质量过滤
                if workflow_info.get("quality_score", 0) < min_quality:
                    continue

                # 2. 计算匹配分数
                score = 0

                # 语义标签匹配（高权重）
                if semantic_tags:
                    workflow_tags = set(workflow_info.get("semantic_tags", []))
                    query_tags = set(semantic_tags)
                    tag_overlap = len(workflow_tags & query_tags)
                    score += tag_overlap * 10  # 每个匹配标签 +10 分

                # 文本关键词匹配（低权重）
                if query:
                    query_lower = query.lower()
                    title = workflow_info.get("task_title", "").lower()
                    desc = workflow_info.get("task_description", "").lower()
                    if query_lower in title:
                        score += 5
                    if query_lower in desc:
                        score += 2

                if score > 0:
                    matches.append((workflow_info, score))

            # 3. 排序并返回 top_k
            matches.sort(key=lambda x: x[1], reverse=True)
            top_matches = matches[:top_k]

            # 4. 加载完整工作流
            result_workflows = []
            for workflow_info, score in top_matches:
                workflow = self._load_workflow(workflow_info["file_path"])
                if workflow:
                    result_workflows.append(workflow)

            self.logger.info(
                f"🔍 Found {len(result_workflows)} similar workflows "
                f"(query='{query}', tags={semantic_tags})"
            )

            return result_workflows

        except Exception as e:
            self.logger.error(f"❌ Failed to find similar workflows: {e}")
            return []

    def get_successful_workflows(
        self, min_quality: float = 0.8, top_k: int = 5
    ) -> List[VideoGenerationWorkflow]:
        """
        获取质量最高的工作流

        Args:
            min_quality: 最低质量阈值
            top_k: 返回数量

        Returns:
            高质量工作流列表
        """
        # 从索引中筛选高质量工作流
        high_quality = [
            info
            for info in self.workflow_index
            if info.get("quality_score", 0) >= min_quality
        ]

        # 按质量排序
        high_quality.sort(key=lambda x: x.get("quality_score", 0), reverse=True)

        # 加载完整工作流
        result = []
        for info in high_quality[:top_k]:
            workflow = self._load_workflow(info["file_path"])
            if workflow:
                result.append(workflow)

        return result

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        if not self.workflow_index:
            return {
                "total_workflows": 0,
                "average_quality": 0.0,
                "style_distribution": {},
                "high_quality_count": 0,
            }

        from collections import Counter

        scores = [w.get("quality_score", 0) for w in self.workflow_index]
        styles = [w.get("style", "Unknown") for w in self.workflow_index]

        return {
            "total_workflows": len(self.workflow_index),
            "average_quality": sum(scores) / len(scores) if scores else 0.0,
            "max_quality": max(scores) if scores else 0.0,
            "style_distribution": dict(Counter(styles)),
            "high_quality_count": len([s for s in scores if s >= 0.8]),
            "total_tools_tracked": sum(
                len(w.get("tools_used", {})) for w in self.workflow_index
            ),
        }

    def _save_workflow(self, workflow: VideoGenerationWorkflow):
        """保存工作流为 Markdown 文件"""
        try:
            # 创建 agent 子目录
            agent_dir = self.storage_path / workflow.agent_title.replace(" ", "_")
            agent_dir.mkdir(exist_ok=True)

            # 文件名：scene_{idx}_{style}.md
            filename = (
                f"scene_{workflow.scene_idx}_{workflow.style.replace(' ', '_')}.md"
            )
            file_path = agent_dir / filename

            # 写入 Markdown
            md_content = workflow.to_markdown()
            file_path.write_text(md_content, encoding="utf-8")

            # 更新索引
            workflow_info = {
                "file_path": str(file_path.relative_to(self.storage_path)),
                "scene_idx": workflow.scene_idx,
                "style": workflow.style,
                "quality_score": workflow.quality_score,
                "semantic_tags": workflow.semantic_tags,
                "task_title": workflow.task_title,
                "task_description": workflow.task_description,
                "timestamp": workflow.timestamp,
            }

            # 移除同一 scene_idx 的旧记录
            self.workflow_index = [
                w
                for w in self.workflow_index
                if w.get("scene_idx") != workflow.scene_idx
            ]

            self.workflow_index.append(workflow_info)
            self._save_index()

            self.logger.info(f"💾 Workflow saved: {file_path.name}")

        except Exception as e:
            self.logger.error(f"❌ Failed to save workflow: {e}")

    def _load_workflow(self, relative_path: str) -> Optional[VideoGenerationWorkflow]:
        """从 Markdown 文件加载工作流"""
        try:
            file_path = self.storage_path / relative_path
            if not file_path.exists():
                return None

            # 读取 Markdown
            md_content = file_path.read_text(encoding="utf-8")

            # 解析 Markdown（简单实现）
            # 提取关键字段
            scene_idx = self._extract_field(md_content, r"\*\*Scene\*\*: (\d+)")
            style = self._extract_field(md_content, r"\*\*Style\*\*: (.+)")
            quality_score = float(
                self._extract_field(md_content, r"\*\*Quality Score\*\*: ([\d.]+)", "0")
            )
            domain = self._extract_field(md_content, r"\*\*Domain\*\*: (.+)", "Unknown")

            # 提取标题
            title_match = re.search(r"^# (.+)$", md_content, re.MULTILINE)
            task_title = title_match.group(1) if title_match else "Unknown Task"

            # 创建简化的工作流对象
            workflow = VideoGenerationWorkflow(
                agent_title="Scene Generator",
                task_title=task_title,
                task_description=f"{style} style scene",
                scene_idx=int(scene_idx) if scene_idx else 0,
                style=style or "Unknown",
                quality_score=quality_score,
                paper_domain=domain,
            )

            return workflow

        except Exception as e:
            self.logger.warning(f"⚠️  Failed to load workflow from {relative_path}: {e}")
            return None

    def _extract_field(self, text: str, pattern: str, default: str = "") -> str:
        """从 Markdown 中提取字段"""
        match = re.search(pattern, text)
        return match.group(1).strip() if match else default

    def _save_index(self):
        """保存索引到 JSON"""
        try:
            with open(self.index_file, "w", encoding="utf-8") as f:
                json.dump(self.workflow_index, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"❌ Failed to save index: {e}")

    def _load_index(self):
        """从 JSON 加载索引"""
        if not self.index_file.exists():
            return

        try:
            with open(self.index_file, "r", encoding="utf-8") as f:
                self.workflow_index = json.load(f)
            self.logger.info(
                f"✅ Loaded {len(self.workflow_index)} workflows from index"
            )
        except Exception as e:
            self.logger.warning(f"⚠️  Failed to load index: {e}")
            self.workflow_index = []

    def clear(self):
        """清空所有工作流（谨慎使用）"""
        import shutil

        try:
            if self.storage_path.exists():
                shutil.rmtree(self.storage_path)
            self.storage_path.mkdir(parents=True, exist_ok=True)

            self.workflow_index = []
            self.logger.info("🗑️  All workflows cleared")
        except Exception as e:
            self.logger.error(f"❌ Failed to clear workflows: {e}")

    def __len__(self):
        return len(self.workflow_index)

    def __repr__(self):
        stats = self.get_stats()
        return (
            f"EnhancedWorkflowMemory("
            f"workflows={len(self.workflow_index)}, "
            f"avg_quality={stats['average_quality']:.2f})"
        )
