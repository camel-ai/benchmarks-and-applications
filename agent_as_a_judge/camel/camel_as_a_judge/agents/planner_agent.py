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
Creates evaluation workflows based on the criteria to be evaluated.
"""

import re
import logging
from typing import Dict, Any, List

from camel.agents import ChatAgent
from camel.messages import BaseMessage

from camel.camel_as_a_judge.models.model_factory import create_model
from camel.camel_as_a_judge.agents.prompts import (
    PLANNER_SYSTEM_PROMPT,
    get_planning_prompt,
)


logger = logging.getLogger(__name__)


class PlannerAgent:
    """
    Agent responsible for creating evaluation workflows.

    Analyzes criteria and determines the optimal sequence of actions
    to gather evidence for evaluation.
    """

    # Available workflow actions
    ACTIONS = [
        "user_query",
        "workspace",
        "locate",
        "read",
        "search",
        "history",
        "trajectory",
    ]

    # Predefined workflows
    COMPREHENSIVE_WORKFLOW = [
        "user_query",
        "workspace",
        "locate",
        "read",
        "search",
        "history",
        "trajectory",
    ]

    EFFICIENT_WORKFLOW = [
        "workspace",
        "locate",
        "read",
        "trajectory",
    ]

    def __init__(
        self,
        model_type: str = None,
        temperature: float = 0.2,
        model=None,
    ):
        """
        Initialize the Planner Agent.

        Args:
            model_type: The model type (defaults to DEFAULT_LLM env var)
            temperature: Temperature for generation
            model: Optional pre-created model instance
        """
        if model is None:
            model = create_model(
                model_type=model_type,
                temperature=temperature,
            )

        sys_msg = BaseMessage.make_assistant_message(
            role_name="Planner",
            content=PLANNER_SYSTEM_PROMPT,
        )

        self.agent = ChatAgent(
            system_message=sys_msg,
            model=model,
        )

    def generate_plan(
        self,
        criteria: str,
        planning_mode: str = "planning",
        has_trajectory: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate an evaluation workflow for the given criteria.

        Args:
            criteria: The requirement to evaluate
            planning_mode: "planning", "comprehensive (no planning)", or "efficient (no planning)"
            has_trajectory: Whether trajectory data is available

        Returns:
            Dictionary with actions list and planning details
        """
        if planning_mode == "comprehensive (no planning)":
            actions = self.COMPREHENSIVE_WORKFLOW.copy()
        elif planning_mode == "efficient (no planning)":
            actions = self.EFFICIENT_WORKFLOW.copy()
        else:
            # Use LLM for planning
            prompt = get_planning_prompt(criteria)
            user_msg = BaseMessage.make_user_message(
                role_name="User",
                content=prompt,
            )

            response = self.agent.step(user_msg)
            response_text = response.msgs[0].content if response.msgs else ""

            actions = self._parse_plan(response_text)

        # Remove trajectory if not available
        if not has_trajectory and "trajectory" in actions:
            actions.remove("trajectory")

        return {
            "actions": actions,
            "planning_mode": planning_mode,
            "criteria": criteria,
        }

    def _parse_plan(self, plan_text: str) -> List[str]:
        """Parse the LLM-generated plan to extract actions."""
        actions = []
        action_patterns = {
            "user_query": r"\[User Query\]",
            "workspace": r"\[Workspace\]",
            "locate": r"\[Locate\]",
            "read": r"\[Read\]",
            "search": r"\[Search\]",
            "history": r"\[History\]",
            "trajectory": r"\[Trajectory\]",
        }

        for line in plan_text.splitlines():
            for action, pattern in action_patterns.items():
                if re.search(pattern, line, re.IGNORECASE):
                    if action not in actions:
                        actions.append(action)
                    break

        # Ensure minimum workflow if nothing parsed
        if not actions:
            actions = ["workspace", "locate", "read"]

        return actions

    def reset(self):
        """Reset the agent state."""
        self.agent.reset()


def create_planner_agent(
    model_type: str = None,
    temperature: float = 0.0,
) -> PlannerAgent:
    """Factory function to create a PlannerAgent."""
    return PlannerAgent(
        model_type=model_type,
        temperature=temperature,
    )
