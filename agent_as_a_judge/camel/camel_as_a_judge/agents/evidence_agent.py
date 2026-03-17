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
Collects and organizes evidence from various sources for evaluation.
"""

import logging
from typing import Dict, Any, List, Optional
from pathlib import Path

from camel.agents import ChatAgent
from camel.messages import BaseMessage

from camel.camel_as_a_judge.models.model_factory import create_model
from camel.camel_as_a_judge.agents.prompts import EVIDENCE_COLLECTOR_SYSTEM_PROMPT

# Lazy import to avoid circular dependency
# from camel.camel_as_a_judge.toolkits.judge_toolkit import JudgeToolkit


logger = logging.getLogger(__name__)


class EvidenceCollectorAgent:
    """
    Agent responsible for collecting and organizing evidence.

    Uses CAMEL's ChatAgent along with JudgeToolkit to gather
    evidence from various sources based on the evaluation workflow.
    """

    def __init__(
        self,
        workspace_path: Optional[str] = None,
        trajectory_file: Optional[str] = None,
        model_type: str = None,
        temperature: float = 0.0,
        model=None,
    ):
        """
        Initialize the Evidence Collector Agent.

        Args:
            workspace_path: Path to the workspace directory
            trajectory_file: Path to the trajectory JSON file
            model_type: The model type (defaults to DEFAULT_LLM env var)
            temperature: Temperature for generation
            model: Optional pre-created model instance
        """
        self.workspace_path = Path(workspace_path) if workspace_path else None
        self.trajectory_file = Path(trajectory_file) if trajectory_file else None

        # Lazy import to avoid circular dependency
        from camel.camel_as_a_judge.toolkits.file_toolkit import (
            FileToolkit,
            list_directory,
        )
        from camel.camel_as_a_judge.toolkits.search_toolkit import (
            CodeSearchToolkit,
            TrajectorySearchToolkit,
        )

        # Initialize sub-toolkits directly to avoid circular import with JudgeToolkit
        self._file_toolkit = FileToolkit()
        self._code_search = CodeSearchToolkit(workspace_path)
        self._trajectory_search = TrajectorySearchToolkit(trajectory_file)
        self._list_directory = list_directory

        if model is None:
            model = create_model(
                model_type=model_type,
                temperature=temperature,
            )

        sys_msg = BaseMessage.make_assistant_message(
            role_name="Evidence Collector",
            content=EVIDENCE_COLLECTOR_SYSTEM_PROMPT,
        )

        self.agent = ChatAgent(
            system_message=sys_msg,
            model=model,
            # No tools for now - evidence collection is handled by methods
        )

    def collect_evidence(
        self,
        criteria: str,
        workflow: List[str],
        user_query: str = "",
        max_tokens_per_source: int = 2000,
    ) -> Dict[str, Any]:
        """
        Collect evidence based on the workflow.

        Args:
            criteria: The requirement to evaluate
            workflow: List of actions to perform
            user_query: Original user query for context
            max_tokens_per_source: Max tokens per evidence source

        Returns:
            Dictionary with collected evidence and metadata
        """
        evidence_parts = []
        located_files = []

        for action in workflow:
            if action == "user_query" and user_query:
                evidence_parts.append(
                    f">>> [Reference] Original User Query:\n{user_query}\n"
                )

            elif action == "workspace":
                workspace_info = self._get_workspace_info()
                evidence_parts.append(
                    f">>> [Key Evidence] Workspace Information:\n{workspace_info}\n"
                )

            elif action == "locate":
                _workspace_structure = (
                    self._list_directory(str(self.workspace_path), 3)
                    if self.workspace_path
                    else ""
                )

                # Extract specific file paths mentioned in the criteria
                import re

                path_pattern = r"`([^`]+\.[a-zA-Z]+)`|`([^`]+/)`"
                mentioned_paths = re.findall(path_pattern, criteria)
                mentioned_paths = [
                    p[0] or p[1] for p in mentioned_paths if p[0] or p[1]
                ]

                # Check if mentioned paths exist - THIS IS CRITICAL FOR EVALUATION
                path_check_results = []
                all_required_paths_exist = True
                failed_paths = []

                for mentioned_path in mentioned_paths:
                    full_path = self.workspace_path / mentioned_path

                    # Handle both file and directory paths
                    if mentioned_path.endswith("/"):
                        # It's a directory requirement
                        exists = full_path.exists() and full_path.is_dir()
                        if exists:
                            # Check if directory has any files
                            has_files = (
                                any(full_path.iterdir())
                                if full_path.exists()
                                else False
                            )
                            if has_files:
                                path_check_results.append(
                                    f"  ✓ Directory `{mentioned_path}`: EXISTS with files"
                                )
                            else:
                                path_check_results.append(
                                    f"  ✗ Directory `{mentioned_path}`: EXISTS but EMPTY"
                                )
                                all_required_paths_exist = False
                                failed_paths.append(mentioned_path)
                        else:
                            path_check_results.append(
                                f"  ✗ Directory `{mentioned_path}`: DOES NOT EXIST"
                            )
                            all_required_paths_exist = False
                            failed_paths.append(mentioned_path)
                    else:
                        # It's a file requirement
                        exists = full_path.exists() and full_path.is_file()
                        if exists:
                            path_check_results.append(
                                f"  ✓ File `{mentioned_path}`: EXISTS at exact path"
                            )
                            located_files.append(str(full_path))
                        else:
                            path_check_results.append(
                                f"  ✗ File `{mentioned_path}`: DOES NOT EXIST at this exact path"
                            )
                            all_required_paths_exist = False
                            failed_paths.append(mentioned_path)

                            # Check if a similar file exists elsewhere
                            filename = Path(mentioned_path).name
                            for alt_file in self.workspace_path.rglob(filename):
                                rel_alt = alt_file.relative_to(self.workspace_path)
                                path_check_results.append(
                                    f"    NOTE: Similar file found at `{rel_alt}` but NOT at required path `{mentioned_path}`"
                                )
                                break

                if path_check_results:
                    # Add very prominent path verification section
                    if all_required_paths_exist:
                        verdict = "✓ ALL REQUIRED PATHS VERIFIED - File/directory requirements are SATISFIED"
                    else:
                        verdict = f"✗ PATH REQUIREMENTS NOT MET - The following required paths do not exist: {', '.join(failed_paths)}"

                    evidence_parts.append(
                        ">>> [CRITICAL - PATH VERIFICATION] (This is the primary evidence for file/directory requirements)\n"
                        + "\n".join(path_check_results)
                        + "\n\n"
                        + f"**VERDICT: {verdict}**\n"
                    )

                # Also find Python files in src directory
                if self.workspace_path:
                    src_dir = self.workspace_path / "src"
                    if src_dir.exists():
                        for file_path in src_dir.glob("*.py"):
                            if str(file_path) not in located_files:
                                located_files.append(str(file_path))

                # Limit to first 10 files
                located_files = located_files[:10]

                evidence_parts.append(
                    f">>> [Reference] Located Files:\n{', '.join(located_files)}\n"
                )

            elif action == "read":
                # Read located files, or read all relevant files if none located
                files_to_read = located_files[:5] if located_files else []

                # If no files located, try to read common files from workspace
                if not files_to_read and self.workspace_path:
                    for ext in ["*.py", "*.md", "*.txt", "*.json"]:
                        for file_path in self.workspace_path.rglob(ext):
                            files_to_read.append(str(file_path))
                            if len(files_to_read) >= 5:
                                break
                        if len(files_to_read) >= 5:
                            break

                for file_path in files_to_read:
                    try:
                        content = self._file_toolkit.read_file(file_path)
                        # Truncate content
                        if len(content) > max_tokens_per_source * 4:
                            content = (
                                content[: max_tokens_per_source * 4]
                                + "\n...[truncated]"
                            )
                        evidence_parts.append(
                            f">>> [Key Evidence] Content of {file_path}:\n```\n{content}\n```\n"
                        )
                    except Exception as e:
                        logger.warning(f"Could not read file {file_path}: {e}")

            elif action == "search":
                # Index workspace if needed
                if self.workspace_path and not self._code_search.file_contents:
                    self._code_search.index_workspace(str(self.workspace_path))
                search_results = self._code_search.semantic_search(criteria, 3)
                evidence_parts.append(
                    f">>> [Reference] Search Results:\n{search_results}\n"
                )

            elif action == "trajectory":
                if self.trajectory_file and self.trajectory_file.exists():
                    # Load trajectory if needed
                    if not self._trajectory_search.processed_data:
                        self._trajectory_search.load_trajectory(
                            str(self.trajectory_file)
                        )
                    trajectory_results = self._trajectory_search.search_trajectory(
                        criteria, 3
                    )
                    evidence_parts.append(
                        f">>> [Reference] Trajectory Evidence:\n{trajectory_results}\n"
                    )

            elif action == "history":
                # Placeholder for historical judgments
                evidence_parts.append(
                    ">>> [Reference] Historical Judgments: None available\n"
                )

        combined_evidence = "\n".join(evidence_parts)

        return {
            "evidence": combined_evidence,
            "located_files": located_files,
            "actions_performed": workflow,
        }

    def _get_workspace_info(self) -> str:
        """Get comprehensive workspace information."""
        if self.workspace_path is None:
            return "Error: Workspace path not configured."

        structure = self._list_directory(str(self.workspace_path), 2)

        # Count files by type
        file_counts = {}
        for file_path in self.workspace_path.rglob("*"):
            if file_path.is_file():
                ext = file_path.suffix.lower() or "no extension"
                file_counts[ext] = file_counts.get(ext, 0) + 1

        stats = "\nFile Statistics:\n"
        for ext, count in sorted(file_counts.items(), key=lambda x: -x[1])[:10]:
            stats += f"  {ext}: {count} files\n"

        return f"Workspace: {self.workspace_path}\n\nStructure:\n{structure}\n{stats}"

    def setup_workspace(
        self,
        workspace_path: str,
        trajectory_file: Optional[str] = None,
    ):
        """
        Configure the workspace and trajectory file.

        Args:
            workspace_path: Path to the workspace directory
            trajectory_file: Optional path to the trajectory JSON file
        """
        from camel.camel_as_a_judge.toolkits.file_toolkit import (
            FileToolkit,
            list_directory,
        )
        from camel.camel_as_a_judge.toolkits.search_toolkit import (
            CodeSearchToolkit,
            TrajectorySearchToolkit,
        )

        self.workspace_path = Path(workspace_path)
        self.trajectory_file = Path(trajectory_file) if trajectory_file else None

        # Reinitialize toolkits
        self._file_toolkit = FileToolkit()
        self._code_search = CodeSearchToolkit(workspace_path)
        self._list_directory = list_directory

        if trajectory_file:
            self._trajectory_search = TrajectorySearchToolkit(trajectory_file)

    def reset(self):
        """Reset the agent state."""
        self.agent.reset()


def create_evidence_agent(
    workspace_path: Optional[str] = None,
    trajectory_file: Optional[str] = None,
    model_type: str = None,
    temperature: float = 0.0,
) -> EvidenceCollectorAgent:
    """Factory function to create an EvidenceCollectorAgent."""
    return EvidenceCollectorAgent(
        workspace_path=workspace_path,
        trajectory_file=trajectory_file,
        model_type=model_type,
        temperature=temperature,
    )
