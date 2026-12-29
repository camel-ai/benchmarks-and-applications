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
Main CamelJudgeAgent for CAMEL-based Agent-as-a-Judge.

This is the primary interface for evaluating developer agent outputs.

Features:
- Graph/AST construction
- Multi-strategy text retrieval (BM25, embedding, fuzzy, LLM summary)
- Multimodal support (images, videos, PDFs)
- Cost tracking
- Memory for historical judgments
- Workspace statistics
"""

import os
import json
import time
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler

from camel_as_a_judge.config import JudgeConfig
from camel_as_a_judge.models.model_factory import create_model
from camel_as_a_judge.toolkits.judge_toolkit import JudgeToolkit
from camel_as_a_judge.agents.judge_agent import JudgeAgent
from camel_as_a_judge.agents.planner_agent import PlannerAgent
from camel_as_a_judge.agents.locator_agent import LocatorAgent
from camel_as_a_judge.agents.evidence_agent import EvidenceCollectorAgent
from camel_as_a_judge.workforce.judge_workforce import JudgeWorkforce
from camel_as_a_judge.utils.truncate import truncate_string
from camel_as_a_judge.utils.display import display_judgment
from camel_as_a_judge.utils.cost import Cost
from camel_as_a_judge.utils.memory import Memory
from camel_as_a_judge.utils.statistics import Statistics


# Load .env from project root
PROJECT_ROOT = Path(__file__).parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)

console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[RichHandler()],
)
logger = logging.getLogger(__name__)


class CamelJudgeAgent:
    """
    CAMEL-based implementation of Agent-as-a-Judge.

    Provides a scalable, multi-agent approach to evaluating developer agent outputs
    using CAMEL-AI's advanced capabilities.

    Features:
    - Multi-agent workforce for parallel evaluation
    - Flexible model configuration via CAMEL ModelFactory
    - Tool-based evidence collection
    - Graph/AST construction for code analysis
    - Multi-strategy trajectory search (BM25, embedding, fuzzy, LLM)
    - Multimodal support (images, videos, PDFs)
    - Cost tracking for all LLM calls
    - Memory for historical judgments
    - Workspace statistics
    - Compatible with original JudgeAgent interface
    """

    # Class-level counter for total checks across all instances
    total_check = 0

    def __init__(
        self,
        workspace: Path,
        instance: Path,
        judge_dir: Path,
        config: JudgeConfig,
        trajectory_file: Optional[Path] = None,
        use_workforce: bool = False,
    ):
        """
        Initialize the CAMEL Judge Agent.

        Args:
            workspace: Path to the workspace directory to evaluate
            instance: Path to the instance JSON file with requirements
            judge_dir: Directory for storing judgment results
            config: Configuration object
            trajectory_file: Optional path to execution trajectory
            use_workforce: Whether to use multi-agent workforce (scalable)
        """
        self.workspace = Path(workspace)
        self.instance = Path(instance)
        self.judge_dir = Path(judge_dir)
        self.trajectory_file = Path(trajectory_file) if trajectory_file else None
        self.config = config
        self.use_workforce = use_workforce

        # Create judge directory
        self.judge_workspace = self.judge_dir / self.workspace.name
        self.judge_workspace.mkdir(parents=True, exist_ok=True)

        # Create model
        self.model = create_model(
            model_type=config.model_type,
            temperature=config.temperature,
        )

        # Initialize toolkit with full configuration
        self.toolkit = JudgeToolkit(
            workspace_path=str(self.workspace),
            trajectory_file=str(self.trajectory_file) if self.trajectory_file else None,
            include_dirs=config.include_dirs,
            exclude_dirs=config.exclude_dirs,
            exclude_files=getattr(config, "exclude_files", [".DS_Store"]),
            model=self.model,
        )

        # Initialize agents (lazy-loaded)
        self._planner = None
        self._locator = None
        self._evidence_collector = None
        self._judge = None
        self._workforce = None

        # Cost tracking
        self._cost = Cost()

        # Memory for historical judgments
        self._memory = None

        # Statistics (lazy-loaded)
        self._statistics = None

        # Statistics
        self.judge_stats = []
        self.total_time = 0.0

        # Load workspace structure
        self._workspace_structure = None

        # Build graph if needed
        self._construct_graph_if_needed()

    def _construct_graph_if_needed(self):
        """Construct code graph if not already cached."""
        graph_file = self.judge_workspace / "graph.pkl"
        tags_file = self.judge_workspace / "tags.json"
        structure_file = self.judge_workspace / "tree_structure.json"

        if not (graph_file.exists() and tags_file.exists() and structure_file.exists()):
            self.construct_graph()

    @property
    def cost(self) -> Cost:
        """Get the cost tracker."""
        return self._cost

    @property
    def memory(self) -> Memory:
        """Get/create memory for historical judgments."""
        if self._memory is None:
            instance_data = self._load_instance_data()
            if instance_data and "name" in instance_data:
                memory_file = self.judge_dir / f"{instance_data['name']}_memory.json"
                self._memory = Memory(memory_file)
        return self._memory

    @property
    def statistics(self) -> Statistics:
        """Get workspace statistics calculator."""
        if self._statistics is None:
            self._statistics = Statistics(self.workspace)
        return self._statistics

    @property
    def planner(self) -> PlannerAgent:
        """Lazy-loaded planner agent."""
        if self._planner is None:
            self._planner = PlannerAgent(model=self.model)
        return self._planner

    @property
    def locator(self) -> LocatorAgent:
        """Lazy-loaded locator agent."""
        if self._locator is None:
            self._locator = LocatorAgent(model=self.model)
        return self._locator

    @property
    def evidence_collector(self) -> EvidenceCollectorAgent:
        """Lazy-loaded evidence collector agent."""
        if self._evidence_collector is None:
            self._evidence_collector = EvidenceCollectorAgent(
                workspace_path=str(self.workspace),
                trajectory_file=str(self.trajectory_file)
                if self.trajectory_file
                else None,
                model=self.model,
            )
        return self._evidence_collector

    @property
    def judge(self) -> JudgeAgent:
        """Lazy-loaded judge agent."""
        if self._judge is None:
            self._judge = JudgeAgent(model=self.model)
        return self._judge

    @property
    def workforce(self) -> JudgeWorkforce:
        """Lazy-loaded workforce for scalable evaluation."""
        if self._workforce is None:
            self._workforce = JudgeWorkforce(
                workspace_path=str(self.workspace),
                trajectory_file=str(self.trajectory_file)
                if self.trajectory_file
                else None,
                model_type=self.config.model_type,
                enable_multi_judge=True,
            )
        return self._workforce

    def construct_graph(self):
        """
        Construct the code graph for the workspace.

        Builds AST tags and a networkx graph of code relationships.
        Saves graph.pkl, tags.json, and tree_structure.json to judge_workspace.
        """
        logger.info("Constructing code graph...")

        # Build graph
        tags, graph = self.toolkit.build_graph()

        # Save to disk
        self.toolkit.save_graph(self.judge_workspace)

        # Save file structure
        self._save_file_structure()

        logger.info(f"Graph construction complete. Tags: {len(tags) if tags else 0}")

    def _save_file_structure(self):
        """Save the workspace file structure to disk."""

        def build_tree_structure(current_path):
            tree = {}
            for root, dirs, files in os.walk(current_path):
                dirs[:] = [
                    d
                    for d in dirs
                    if not any(excluded in d for excluded in self.config.exclude_dirs)
                ]
                relative_root = os.path.relpath(root, self.workspace)
                tree[relative_root] = {
                    file: None
                    for file in files
                    if not file.startswith(".")
                    and file not in getattr(self.config, "exclude_files", [])
                }
            return tree

        tree_structure = build_tree_structure(self.workspace)
        workspace_info = {
            "workspace": str(self.workspace),
            "tree_structure": tree_structure,
        }
        save_path = self.judge_workspace / "tree_structure.json"
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(workspace_info, f, indent=4)

    def judge_anything(self) -> List[Dict[str, Any]]:
        """
        Evaluate all requirements from the instance file.

        Compatible with original JudgeAgent.judge_anything() interface.

        Returns:
            List of judgment results
        """
        logger.info(f"Judging requirements for instance: {self.instance.name}")
        instance_data = self._load_instance_data()

        if not instance_data:
            logger.error("Could not load instance data")
            return []

        requirements = instance_data.get("requirements", [])
        user_query = instance_data.get("query", "")

        for i, requirement in enumerate(requirements):
            criteria = requirement.get("criteria", "")
            if not criteria:
                continue

            logger.info(f"Evaluating requirement {i + 1}/{len(requirements)}")

            # Generate workflow based on planning mode
            if self.config.planning == "planning":
                plan_result = self.planner.generate_plan(
                    criteria=criteria,
                    planning_mode=self.config.planning,
                    has_trajectory=self.trajectory_file is not None,
                )
                workflow = plan_result["actions"]
                planning_cost = plan_result.get("cost", 0)
                self._cost.add_cost(planning_cost)
            elif self.config.planning == "comprehensive (no planning)":
                workflow = [
                    "user_query",
                    "workspace",
                    "locate",
                    "read",
                    "search",
                    "history",
                    "trajectory",
                ]
            else:  # efficient (no planning)
                workflow = ["workspace", "locate", "read", "trajectory"]

            # Remove trajectory if in black_box mode
            if self.config.setting == "black_box" and "trajectory" in workflow:
                workflow.remove("trajectory")

            # Collect evidence and judge
            start_time = time.time()
            result = self.check_requirement(criteria, workflow, user_query)
            total_time = time.time() - start_time

            # Record stats
            judgment_entry = {
                "requirement_index": i,
                "criteria": criteria,
                "satisfied": result["satisfied"],
                "reason": result.get("reason", ""),
                "llm_stats": result.get("llm_stats", {}),
                "total_time": total_time,
            }
            self.judge_stats.append(judgment_entry)
            self.total_time += total_time
            CamelJudgeAgent.total_check += 1

            # Add to memory
            if self.memory:
                self.memory.add_judgment(
                    criteria=criteria,
                    satisfied=result["satisfied"],
                    reason=[result.get("reason", "")],
                )

            # Display judgment
            console.print(
                display_judgment(
                    criteria=criteria,
                    satisfied=result["satisfied"],
                    reason=result.get("reason", ""),
                )
            )

            # Save incrementally
            self._save_judgment_data(instance_data)

        logger.info(f"Total requirements checked: {len(self.judge_stats)}")
        logger.info(f"Total cost: ${self._cost.accumulated_cost:.4f}")

        return self.judge_stats

    def check_requirement(
        self,
        criteria: str,
        workflow: List[str],
        user_query: str = "",
    ) -> Dict[str, Any]:
        """
        Evaluate a single requirement.

        Args:
            criteria: The requirement to evaluate
            workflow: List of evidence collection actions
            user_query: Original user query for context

        Returns:
            Judgment result with satisfied status, reasoning, and stats
        """
        start_time = time.time()
        total_llm_stats = {
            "cost": 0.0,
            "inference_time": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

        # Collect evidence using enhanced evidence collector
        evidence_result = self._collect_evidence(criteria, workflow, user_query)
        evidence = evidence_result.get("evidence", "")

        # Add any trajectory LLM costs
        if "llm_stats" in evidence_result:
            for key in total_llm_stats:
                total_llm_stats[key] += evidence_result["llm_stats"].get(key, 0)

        # Truncate evidence if needed
        evidence = truncate_string(evidence, max_tokens=8000)

        # Make judgment
        judgment = self.judge.judge(
            criteria=criteria,
            evidence=evidence,
            majority_vote=self.config.majority_vote,
            critical_threshold=self.config.critical_threshold,
        )

        # Track cost
        inference_time = time.time() - start_time
        total_llm_stats["inference_time"] += inference_time

        judgment["llm_stats"] = total_llm_stats
        self._cost.add_cost(total_llm_stats["cost"])

        return judgment

    def score_requirement(
        self,
        criteria: str,
        workflow: List[str],
        user_query: str = "",
    ) -> Dict[str, Any]:
        """
        Evaluate a single requirement and return a numeric score (1-10).

        This method is designed for benchmarking compatibility with other judges
        that use numeric scoring (e.g., GPT-4, Ollama).

        Args:
            criteria: The requirement to evaluate
            workflow: List of evidence collection actions
            user_query: Original user query for context

        Returns:
            Result with score (1-10), reasoning, and stats
        """
        start_time = time.time()
        total_llm_stats = {
            "cost": 0.0,
            "inference_time": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

        # Collect evidence using enhanced evidence collector
        evidence_result = self._collect_evidence(criteria, workflow, user_query)
        evidence = evidence_result.get("evidence", "")

        # Add any trajectory LLM costs
        if "llm_stats" in evidence_result:
            for key in total_llm_stats:
                total_llm_stats[key] += evidence_result["llm_stats"].get(key, 0)

        # Truncate evidence if needed
        evidence = truncate_string(evidence, max_tokens=8000)

        # Get numeric score from judge
        score_result = self.judge.score(
            criteria=criteria,
            evidence=evidence,
            majority_vote=self.config.majority_vote,
        )

        # Track cost
        inference_time = time.time() - start_time
        total_llm_stats["inference_time"] += inference_time

        result = {
            "score": score_result["score"],
            "reasoning": score_result["reasoning"],
            "all_scores": score_result.get("all_scores", []),
            "llm_stats": total_llm_stats,
        }

        self._cost.add_cost(total_llm_stats["cost"])

        return result

    def _collect_evidence(
        self,
        criteria: str,
        workflow: List[str],
        user_query: str = "",
    ) -> Dict[str, Any]:
        """
        Collect evidence using all available tools.

        This method uses the advanced toolkits for comprehensive evidence gathering.
        """
        evidence_parts = []
        located_files = []
        llm_stats = {
            "cost": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "inference_time": 0,
        }

        workspace_info = truncate_string(self.display_tree(), max_tokens=2000)

        for info_type in workflow:
            if info_type == "user_query" and user_query:
                evidence_parts.append(
                    f">>> [Reference] Original User Query:\n\n{user_query}\n\n"
                )
                logger.info(f">>> [Reference] Original User Query:\n\n{user_query}\n\n")

            elif info_type == "workspace":
                evidence_parts.append(
                    f">>> [Key Evidence] Workspace Structure:\n\n{workspace_info}\n\n"
                )
                # logger.info(f">>> [Key Evidence] Workspace Structure:\n\n{workspace_info}\n\n")

            elif info_type == "locate":
                # Use the locator to find relevant files
                locate_result = self.locate_file(criteria, workspace_info)
                located_files_relative = locate_result.get("file_paths", [])

                # Convert relative paths to absolute paths
                located_files = []
                for f in located_files_relative:
                    # Handle both relative and absolute paths
                    if Path(f).is_absolute():
                        full_path = Path(f)
                    else:
                        full_path = self.workspace / f
                        # The tree shown to the locator starts with the workspace's own
                        # folder name ("ws/"), so it often answers "ws/answer.md".
                        parts = Path(f).parts
                        if (
                            not full_path.exists()
                            and len(parts) > 1
                            and parts[0] == self.workspace.name
                        ):
                            full_path = self.workspace.joinpath(*parts[1:])

                    if full_path.exists():
                        located_files.append(str(full_path))
                    else:
                        logger.debug(f"Located file not found: {f}")

                # Also check for specific paths mentioned in criteria
                import re

                path_pattern = r"`([^`]+\.[a-zA-Z]+)`|`([^`]+/)`"
                mentioned_paths = re.findall(path_pattern, criteria)
                mentioned_paths = [
                    p[0] or p[1] for p in mentioned_paths if p[0] or p[1]
                ]

                path_check_results = []
                for mentioned_path in mentioned_paths:
                    full_path = self.workspace / mentioned_path
                    if mentioned_path.endswith("/"):
                        exists = full_path.exists() and full_path.is_dir()
                        has_files = any(full_path.iterdir()) if exists else False
                        if exists and has_files:
                            path_check_results.append(
                                f"  ✓ Directory `{mentioned_path}`: EXISTS with files"
                            )
                        elif exists:
                            path_check_results.append(
                                f"  ✗ Directory `{mentioned_path}`: EXISTS but EMPTY"
                            )
                        else:
                            path_check_results.append(
                                f"  ✗ Directory `{mentioned_path}`: DOES NOT EXIST"
                            )
                    else:
                        exists = full_path.exists() and full_path.is_file()
                        if exists:
                            path_check_results.append(
                                f"  ✓ File `{mentioned_path}`: EXISTS at exact path"
                            )
                            if str(full_path) not in located_files:
                                located_files.append(str(full_path))
                        else:
                            path_check_results.append(
                                f"  ✗ File `{mentioned_path}`: DOES NOT EXIST at this exact path"
                            )
                            # Check for similar file elsewhere
                            filename = Path(mentioned_path).name
                            for alt_file in self.workspace.rglob(filename):
                                rel_alt = alt_file.relative_to(self.workspace)
                                path_check_results.append(
                                    f"    NOTE: Similar file found at `{rel_alt}` but NOT at required path"
                                )
                                break

                if path_check_results:
                    all_exist = all("✓" in r for r in path_check_results)
                    verdict = (
                        "✓ ALL REQUIRED PATHS VERIFIED"
                        if all_exist
                        else "✗ PATH REQUIREMENTS NOT MET"
                    )
                    evidence_parts.append(
                        ">>> [CRITICAL - PATH VERIFICATION]\n"
                        + "\n".join(path_check_results)
                        + f"\n\n**VERDICT: {verdict}**\n"
                    )

                evidence_parts.append(
                    f">>> [Reference] Located Files:\n\n{located_files}\n\n"
                )
                logger.info(f">>> [Reference] Located Files:\n\n{located_files}\n\n")

            elif info_type == "read" and located_files:
                for file_path in located_files[:5]:  # Limit to 5 files
                    try:
                        content = self.toolkit.read_file(file_path)
                        content = truncate_string(content, max_tokens=2000)
                        evidence_parts.append(
                            f">>> [Key Evidence] Content of {file_path}:\n```\n{content}\n```\n"
                        )
                        logger.info(
                            f">>> [Key Evidence] Content of Files:\n\nContent of {file_path}:\n```\n{truncate_string(content, max_tokens=2000)}\n```\n"
                        )
                    except Exception as e:
                        logger.warning(f"Could not read file {file_path}: {e}")

            elif info_type == "search":
                search_results = self.toolkit.search_code(criteria, "semantic", 3)
                evidence_parts.append(
                    f">>> [Reference] Search Results:\n\n{search_results}\n\n"
                )
                logger.info(
                    f">>> [Reference] Relevant Search Evidence:\n\n{search_results}\n\n"
                )

            elif info_type == "history":
                if self.memory:
                    historical_evidence = self.memory.get_historical_evidence()
                    evidence_parts.append(
                        f">>> [Reference] Historical Judgments:\n\n{historical_evidence}\n\n"
                    )
                    logger.info(
                        f">>> [Reference] Historical Judgments:\n\n{historical_evidence}\n\n"
                    )
                else:
                    logger.warning(
                        ">>> [Reference] No historical evidence available (memory is None)"
                    )

            elif info_type == "trajectory":
                # Use LLM summary for trajectory analysis (most powerful method)
                trajectory_stats = self.toolkit.trajectory_llm_summary(criteria)
                trajectory_analysis = trajectory_stats.get("trajectory_analysis", "")
                evidence_parts.append(
                    f">>> [Reference] Trajectory Evidence:\n\n{trajectory_analysis}\n\n"
                )
                logger.info(
                    f">>> [Reference] Trajectory Evidence:\n\n{trajectory_analysis}\n\n"
                )

                # Track LLM costs from trajectory analysis
                for key in ["cost", "input_tokens", "output_tokens", "inference_time"]:
                    if key in trajectory_stats:
                        llm_stats[key] += trajectory_stats[key]

        combined_evidence = "\n".join(evidence_parts)

        return {
            "evidence": combined_evidence,
            "located_files": located_files,
            "llm_stats": llm_stats,
        }

    def locate_file(self, criteria: str, workspace_info: str) -> Dict[str, Any]:
        """
        Locate relevant files for a requirement.

        Args:
            criteria: The requirement to find files for
            workspace_info: Workspace structure string

        Returns:
            Dict with file_paths and llm_stats
        """
        return self.locator.locate_files(criteria, workspace_info)

    def ask_anything(self, question: str) -> str:
        """
        Answer any question about the workspace.

        Args:
            question: The question to answer

        Returns:
            The answer based on workspace analysis
        """
        workflow = ["workspace", "locate", "read", "search"]

        evidence_result = self._collect_evidence(
            criteria=question,
            workflow=workflow,
            user_query=question,
        )

        evidence = evidence_result.get("evidence", "")
        evidence = truncate_string(evidence, max_tokens=8000)

        return self.judge.ask(question, evidence)

    def display_tree(self, max_depth: int = 3) -> str:
        """
        Display the workspace directory structure.

        Args:
            max_depth: Maximum depth to display

        Returns:
            Formatted tree string
        """
        return self.toolkit.list_workspace(max_depth)

    def get_workspace_info(self) -> str:
        """Get comprehensive workspace information."""
        return self.toolkit.get_workspace_info()

    def get_workspace_statistics(self) -> Dict[str, Any]:
        """
        Get detailed workspace statistics.

        Returns:
            Dict with file counts, lines of code, etc.
        """
        return self.toolkit.get_workspace_statistics()

    def get_cost_summary(self) -> Dict[str, Any]:
        """
        Get cost tracking summary.

        Returns:
            Dict with accumulated_cost, individual costs, etc.
        """
        return self._cost.get()

    def _load_instance_data(self) -> Optional[Dict[str, Any]]:
        """Load instance data from JSON file."""
        if not self.instance.exists():
            return None

        try:
            with open(self.instance, "r") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing instance file: {e}")
            return None

    def _save_judgment_data(self, instance_data: Dict[str, Any]):
        """Save judgment results to file."""
        output_file = self.judge_dir / self.instance.name

        # Clean up stats for saving
        clean_stats = []
        for judgment in self.judge_stats:
            clean_judgment = judgment.copy()
            if "llm_stats" in clean_judgment:
                # Remove large response texts
                llm_stats = clean_judgment["llm_stats"].copy()
                llm_stats.pop("llm_response", None)
                llm_stats.pop("trajectory_analysis", None)
                clean_judgment["llm_stats"] = llm_stats
            clean_stats.append(clean_judgment)

        instance_data["judge_stats"] = clean_stats
        instance_data["judge_config"] = {
            "setting": self.config.setting,
            "planning": self.config.planning,
            "model": self.config.model_type,
            "total_cost": self._cost.accumulated_cost,
        }

        with open(output_file, "w") as f:
            json.dump(instance_data, f, indent=2)

        # Also save memory
        if self.memory:
            self.memory.save_to_file()

        logger.info(f"Saved judgment results to {output_file}")


def create_camel_judge(
    workspace: str,
    instance: str,
    judge_dir: str,
    trajectory_file: Optional[str] = None,
    setting: str = "gray_box",
    planning: str = "efficient (no planning)",
    model_type: str = None,
) -> CamelJudgeAgent:
    """
    Factory function to create a CamelJudgeAgent.

    Args:
        workspace: Path to the workspace directory
        instance: Path to the instance JSON file
        judge_dir: Directory for storing results
        trajectory_file: Optional path to trajectory file
        setting: Evaluation setting ("gray_box" or "black_box")
        planning: Planning mode
        model_type: Model to use (defaults to DEFAULT_LLM env var)

    Returns:
        Configured CamelJudgeAgent
    """
    config = JudgeConfig(
        setting=setting,
        planning=planning,
        model_type=model_type or os.getenv("DEFAULT_LLM", "gpt-4o-mini"),
    )

    return CamelJudgeAgent(
        workspace=Path(workspace),
        instance=Path(instance),
        judge_dir=Path(judge_dir),
        config=config,
        trajectory_file=Path(trajectory_file) if trajectory_file else None,
    )


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="CAMEL-based Agent-as-a-Judge")
    parser.add_argument("--workspace", required=True, help="Path to workspace")
    parser.add_argument("--instance", required=True, help="Path to instance JSON")
    parser.add_argument("--judge-dir", required=True, help="Directory for results")
    parser.add_argument("--trajectory", help="Path to trajectory file")
    parser.add_argument(
        "--setting", default="gray_box", choices=["gray_box", "black_box"]
    )
    parser.add_argument("--planning", default="efficient (no planning)")
    parser.add_argument("--model", default=None)

    args = parser.parse_args()

    judge = create_camel_judge(
        workspace=args.workspace,
        instance=args.instance,
        judge_dir=args.judge_dir,
        trajectory_file=args.trajectory,
        setting=args.setting,
        planning=args.planning,
        model_type=args.model,
    )

    results = judge.judge_anything()
    print(f"\nCompleted evaluation of {len(results)} requirements")
    print(f"Total cost: ${judge.get_cost_summary()['accumulated_cost']:.4f}")
