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
Judge Workforce for CAMEL-based Agent-as-a-Judge.

Multi-agent system for scalable requirement evaluation using CAMEL's Workforce.
"""

import logging
import textwrap
from typing import Dict, Any, List, Optional
from pathlib import Path

from camel.agents import ChatAgent
from camel.messages import BaseMessage
from camel.societies.workforce import Workforce
from camel.tasks import Task

from camel.camel_as_a_judge.models.model_factory import create_model
from camel.camel_as_a_judge.toolkits.judge_toolkit import JudgeToolkit


logger = logging.getLogger(__name__)


def create_planner_worker(model=None) -> ChatAgent:
    """Create a planner worker agent."""
    if model is None:
        model = create_model()

    sys_msg = BaseMessage.make_assistant_message(
        role_name="Workflow Planner",
        content=textwrap.dedent("""
            You are a workflow planning specialist for code evaluation.
            Your job is to create optimal evaluation workflows based on the requirements.

            Available actions:
            - [User Query] - Include original context
            - [Workspace] - Analyze project structure
            - [Locate] - Find relevant files
            - [Read] - Read file contents
            - [Search] - Search for code/text
            - [History] - Check past judgments
            - [Trajectory] - Analyze execution steps

            Create an efficient workflow that gathers the necessary evidence.
        """),
    )

    return ChatAgent(system_message=sys_msg, model=model)


def create_locator_worker(model=None, tools=None) -> ChatAgent:
    """Create a file locator worker agent."""
    if model is None:
        model = create_model()

    sys_msg = BaseMessage.make_assistant_message(
        role_name="File Locator",
        content=textwrap.dedent("""
            You are a file location specialist.
            Given a workspace structure and evaluation criteria, identify the most relevant files.

            Focus on:
            - Files with names matching keywords in the criteria
            - Core implementation files (main.py, app.py, etc.)
            - Test files for verification
            - Configuration and data files

            Return file paths, one per line, most relevant first.
        """),
    )

    return ChatAgent(system_message=sys_msg, model=model, tools=tools or [])


def create_evidence_worker(model=None, tools=None) -> ChatAgent:
    """Create an evidence collector worker agent."""
    if model is None:
        model = create_model()

    sys_msg = BaseMessage.make_assistant_message(
        role_name="Evidence Collector",
        content=textwrap.dedent("""
            You are an evidence collection specialist.
            Your job is to gather and organize relevant information from files,
            search results, and execution trajectories.

            For each piece of evidence:
            - Extract the most relevant sections
            - Organize information clearly
            - Note any gaps or missing information

            Present evidence in a structured format.
        """),
    )

    return ChatAgent(system_message=sys_msg, model=model, tools=tools or [])


def create_judge_worker(persona: str, criteria_focus: str, model=None) -> ChatAgent:
    """
    Create a judge worker with a specific persona.

    Args:
        persona: Description of the judge's perspective
        criteria_focus: What aspects the judge focuses on
        model: Optional pre-created model

    Returns:
        Configured ChatAgent for judging
    """
    if model is None:
        model = create_model()

    sys_msg_content = textwrap.dedent(f"""
        You are an impartial judge evaluating code generation outputs.

        Your persona: {persona}

        Your evaluation focus: {criteria_focus}

        When evaluating, you must:
        1. Analyze the provided evidence carefully
        2. Check if the criteria are satisfied
        3. Provide clear reasoning

        Respond with either <SATISFIED> or <UNSATISFIED>, followed by your justification.
    """)

    sys_msg = BaseMessage.make_assistant_message(
        role_name="Judge",
        content=sys_msg_content,
    )

    return ChatAgent(system_message=sys_msg, model=model)


class JudgeWorkforce:
    """
    Multi-agent workforce for scalable requirement evaluation.

    Uses CAMEL's Workforce to orchestrate multiple specialized agents
    for efficient and thorough evaluation.
    """

    def __init__(
        self,
        workspace_path: Optional[str] = None,
        trajectory_file: Optional[str] = None,
        model_type: str = None,
        enable_multi_judge: bool = True,
    ):
        """
        Initialize the Judge Workforce.

        Args:
            workspace_path: Path to the workspace directory
            trajectory_file: Path to the trajectory JSON file
            model_type: The model type (defaults to DEFAULT_LLM env var)
            enable_multi_judge: Whether to use multiple judge perspectives
        """
        self.workspace_path = Path(workspace_path) if workspace_path else None
        self.trajectory_file = Path(trajectory_file) if trajectory_file else None
        self.model_type = model_type
        self.enable_multi_judge = enable_multi_judge

        # Initialize toolkit
        self.toolkit = JudgeToolkit(
            workspace_path=workspace_path,
            trajectory_file=trajectory_file,
        )

        # Create model
        self.model = create_model(
            model_type=model_type,
            temperature=0.0,
        )

        # Create workforce
        self.workforce = None
        self._setup_workforce()

    def _setup_workforce(self):
        """Setup the workforce with all workers."""
        self.workforce = Workforce("Agent-as-a-Judge Evaluation Team")

        tools = self.toolkit.get_tools()

        # Add planner worker
        self.workforce.add_single_agent_worker(
            "Workflow Planner - Creates optimal evaluation workflows",
            worker=create_planner_worker(self.model),
        )

        # Add locator worker
        self.workforce.add_single_agent_worker(
            "File Locator - Identifies relevant files in the workspace",
            worker=create_locator_worker(self.model, tools),
        )

        # Add evidence collector worker
        self.workforce.add_single_agent_worker(
            "Evidence Collector - Gathers and organizes evidence from sources",
            worker=create_evidence_worker(self.model, tools),
        )

        if self.enable_multi_judge:
            # Add multiple judge perspectives
            self.workforce.add_single_agent_worker(
                "Technical Judge - Evaluates code quality and correctness",
                worker=create_judge_worker(
                    persona="Experienced software engineer focused on code quality",
                    criteria_focus="Technical implementation, code structure, best practices",
                    model=self.model,
                ),
            )

            self.workforce.add_single_agent_worker(
                "Requirements Judge - Evaluates requirement satisfaction",
                worker=create_judge_worker(
                    persona="Detail-oriented analyst focused on requirements",
                    criteria_focus="Whether all specified requirements are met",
                    model=self.model,
                ),
            )

            self.workforce.add_single_agent_worker(
                "Holistic Judge - Provides overall assessment",
                worker=create_judge_worker(
                    persona="Senior reviewer with broad perspective",
                    criteria_focus="Overall quality, completeness, and fitness for purpose",
                    model=self.model,
                ),
            )
        else:
            # Add single judge
            self.workforce.add_single_agent_worker(
                "Judge - Evaluates requirement satisfaction",
                worker=create_judge_worker(
                    persona="Impartial evaluator",
                    criteria_focus="All aspects of the criteria",
                    model=self.model,
                ),
            )

    def evaluate_requirement(
        self,
        criteria: str,
        user_query: str = "",
    ) -> Dict[str, Any]:
        """
        Evaluate a single requirement using the workforce.

        Args:
            criteria: The requirement to evaluate
            user_query: Original user query for context

        Returns:
            Evaluation result with satisfaction status and details
        """
        # Get workspace info
        workspace_info = self.toolkit.get_workspace_info()

        # Create task
        task = Task(
            content=textwrap.dedent(f"""
                Evaluate the following requirement:
                {criteria}

                Workflow:
                1. Planner: Create an evaluation workflow
                2. Locator: Identify relevant files
                3. Evidence Collector: Gather evidence from files
                4. Judges: Evaluate if the requirement is satisfied

                Final output should include:
                - Whether the requirement is SATISFIED or UNSATISFIED
                - Detailed reasoning from each judge
                - Summary of evidence used
            """),
            additional_info={
                "workspace_info": workspace_info,
                "user_query": user_query,
                "criteria": criteria,
            },
            id="eval_0",
        )

        # Process task
        result = self.workforce.process_task(task)

        return {
            "criteria": criteria,
            "result": result,
            "kpis": self.workforce.get_workforce_kpis(),
        }

    def evaluate_requirements(
        self,
        requirements: List[Dict[str, str]],
        user_query: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Evaluate multiple requirements.

        Args:
            requirements: List of requirements with 'criteria' key
            user_query: Original user query for context

        Returns:
            List of evaluation results
        """
        results = []

        for i, req in enumerate(requirements):
            criteria = req.get("criteria", "")
            if criteria:
                logger.info(f"Evaluating requirement {i + 1}/{len(requirements)}")
                result = self.evaluate_requirement(criteria, user_query)
                results.append(result)

        return results

    def get_kpis(self) -> Dict[str, Any]:
        """Get workforce KPIs."""
        return self.workforce.get_workforce_kpis()

    def get_log_tree(self) -> str:
        """Get the workforce log tree."""
        return self.workforce.get_workforce_log_tree()

    def dump_logs(self, file_path: str):
        """Dump workforce logs to a file."""
        self.workforce.dump_workforce_logs(file_path)

    def setup_workspace(
        self,
        workspace_path: str,
        trajectory_file: Optional[str] = None,
    ):
        """
        Configure the workspace.

        Args:
            workspace_path: Path to the workspace directory
            trajectory_file: Optional path to the trajectory JSON file
        """
        self.workspace_path = Path(workspace_path)
        self.trajectory_file = Path(trajectory_file) if trajectory_file else None
        self.toolkit.setup_workspace(workspace_path, trajectory_file)
