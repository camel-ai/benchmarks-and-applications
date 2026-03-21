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
Workflow Memory -

 CAMEL  WorkflowMemoryManager
，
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


     CAMEL WorkflowSummary ：
    - Agent title（）
    - Task title（）
    - Task description（）
    - Ordered steps（）
    - Tools used with reasoning（）
    - Failure and recovery strategies（）
    - Semantic tags（）
    """

    agent_title: str = Field(description="Agent ， 'Scene Generator', 'Planner'")
    task_title: str = Field(description="")
    task_description: str = Field(description="")
    ordered_steps: List[str] = Field(default_factory=list, description="")
    tools_used: Dict[str, str] = Field(default_factory=dict, description=" -> ")
    failure_strategies: Dict[str, str] = Field(default_factory=dict, description=" -> ")
    semantic_tags: List[str] = Field(default_factory=list, description="（）")

    # Paper2Video
    scene_idx: int = Field(description="")
    style: str = Field(description="")
    paper_domain: str = Field(default="Unknown", description="")
    quality_score: float = Field(description="")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    def to_markdown(self) -> str:
        """Markdown （CAMEL WorkflowMemoryManager ）"""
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


    :
    1.
    2.  WorkflowSummary
    3.  Markdown （ agent_title ）
    4.
    5.

    :
    ```
    workflows/
    ├── Scene_Generator/
    │   ├── scene_1_Professional.md
    │   ├── scene_2_Slides.md
    │   └── ...
    ├── Planner/
    │   └── ...
    └── index.json  #
    ```
    """

    def __init__(self, storage_path: Path, logger: Optional[logging.Logger] = None):
        """


        Args:
            storage_path:
            logger:
        """
        self.storage_path = Path(storage_path) / "workflows"
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)

        # （）
        self.index_file = self.storage_path / "index.json"
        self.workflow_index: List[Dict[str, Any]] = []

        #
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


        Args:
            scene_idx:
            style:
            low_plan:
            tool_calls:
            final_quality:
            reflection_feedback: （）
            paper_domain:
        """
        try:
            # 1.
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

            # 2.
            tools_used = {}
            for call in tool_calls:
                reason = f"For {call.task_type}"
                if call.input_params:
                    #
                    key_params = {
                        k: v
                        for k, v in call.input_params.items()
                        if k in ["prompt", "style", "duration"]
                    }
                    if key_params:
                        reason += f", params: {key_params}"
                tools_used[call.tool_name] = reason

            # 3.
            failure_strategies = {}
            for call in tool_calls:
                if not call.success:
                    failure_strategies[call.tool_name] = (
                        "Retry up to 3 times with adjusted parameters"
                    )

            # 4.
            semantic_tags = [
                style,
                f"quality_{int(final_quality * 10)}",  # quality_9, quality_8, etc.
                f"scene_{scene_idx}",
                paper_domain.lower().replace(" ", "_"),
            ]

            #
            for call in tool_calls:
                semantic_tags.append(call.tool_name)
                if call.task_type:
                    semantic_tags.append(call.task_type.replace(" ", "_"))

            #
            semantic_tags = list(set(semantic_tags))

            # 5.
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

            # 6.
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


        Args:
            query: （）
            semantic_tags: （）
            min_quality:
            top_k:

        Returns:
            （）
        """
        try:
            matches = []

            for workflow_info in self.workflow_index:
                # 1.
                if workflow_info.get("quality_score", 0) < min_quality:
                    continue

                # 2.
                score = 0

                # （）
                if semantic_tags:
                    workflow_tags = set(workflow_info.get("semantic_tags", []))
                    query_tags = set(semantic_tags)
                    tag_overlap = len(workflow_tags & query_tags)
                    score += tag_overlap * 10  #  +10

                # （）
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

            # 3.  top_k
            matches.sort(key=lambda x: x[1], reverse=True)
            top_matches = matches[:top_k]

            # 4.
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


        Args:
            min_quality:
            top_k:

        Returns:

        """
        #
        high_quality = [
            info
            for info in self.workflow_index
            if info.get("quality_score", 0) >= min_quality
        ]

        #
        high_quality.sort(key=lambda x: x.get("quality_score", 0), reverse=True)

        #
        result = []
        for info in high_quality[:top_k]:
            workflow = self._load_workflow(info["file_path"])
            if workflow:
                result.append(workflow)

        return result

    def get_stats(self) -> Dict[str, Any]:
        """"""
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
        """Markdown"""
        try:
            #  agent
            agent_dir = self.storage_path / workflow.agent_title.replace(" ", "_")
            agent_dir.mkdir(exist_ok=True)

            # ：scene_{idx}_{style}.md
            filename = (
                f"scene_{workflow.scene_idx}_{workflow.style.replace(' ', '_')}.md"
            )
            file_path = agent_dir / filename

            #  Markdown
            md_content = workflow.to_markdown()
            file_path.write_text(md_content, encoding="utf-8")

            #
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

            #  scene_idx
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
        """Markdown"""
        try:
            file_path = self.storage_path / relative_path
            if not file_path.exists():
                return None

            #  Markdown
            md_content = file_path.read_text(encoding="utf-8")

            #  Markdown（）
            #
            scene_idx = self._extract_field(md_content, r"\*\*Scene\*\*: (\d+)")
            style = self._extract_field(md_content, r"\*\*Style\*\*: (.+)")
            quality_score = float(
                self._extract_field(md_content, r"\*\*Quality Score\*\*: ([\d.]+)", "0")
            )
            domain = self._extract_field(md_content, r"\*\*Domain\*\*: (.+)", "Unknown")

            #
            title_match = re.search(r"^# (.+)$", md_content, re.MULTILINE)
            task_title = title_match.group(1) if title_match else "Unknown Task"

            #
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
        """Markdown"""
        match = re.search(pattern, text)
        return match.group(1).strip() if match else default

    def _save_index(self):
        """JSON"""
        try:
            with open(self.index_file, "w", encoding="utf-8") as f:
                json.dump(self.workflow_index, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"❌ Failed to save index: {e}")

    def _load_index(self):
        """JSON"""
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
        """（）"""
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
