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
Locates relevant files in the workspace based on evaluation criteria.
"""

import logging
from typing import Dict, Any, List

from camel.agents import ChatAgent
from camel.messages import BaseMessage

from camel.camel_as_a_judge.models.model_factory import create_model
from camel.camel_as_a_judge.agents.prompts import (
    LOCATOR_SYSTEM_PROMPT,
    get_locate_prompt,
)


logger = logging.getLogger(__name__)


class LocatorAgent:
    """
    Agent responsible for locating relevant files.

    Uses CAMEL's ChatAgent to analyze workspace structure and
    identify files relevant to the evaluation criteria.
    """

    def __init__(
        self,
        model_type: str = None,
        temperature: float = 0.0,
        model=None,
    ):
        """
        Initialize the Locator Agent.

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
            role_name="Locator",
            content=LOCATOR_SYSTEM_PROMPT,
        )

        self.agent = ChatAgent(
            system_message=sys_msg,
            model=model,
        )

    def locate_files(
        self,
        criteria: str,
        workspace_info: str,
        max_files: int = 5,
    ) -> Dict[str, Any]:
        """
        Locate relevant files based on the criteria.

        Args:
            criteria: The requirement to evaluate
            workspace_info: The workspace structure information
            max_files: Maximum number of files to return

        Returns:
            Dictionary with file paths and location details
        """
        prompt = get_locate_prompt(criteria, workspace_info)
        user_msg = BaseMessage.make_user_message(
            role_name="User",
            content=prompt,
        )

        response = self.agent.step(user_msg)
        response_text = response.msgs[0].content if response.msgs else ""

        file_paths = self._parse_file_paths(response_text)

        return {
            "file_paths": file_paths[:max_files],
            "raw_response": response_text,
        }

    def _parse_file_paths(self, response: str) -> List[str]:
        """Parse the response to extract file paths."""
        file_paths = []

        for line in response.splitlines():
            cleaned_line = line.strip()

            # Skip empty lines and headers
            if not cleaned_line or cleaned_line.startswith("#"):
                continue

            # Handle paths with delimiters
            if "$" in cleaned_line:
                paths = [
                    path.strip()
                    for path in cleaned_line.split("$")
                    if self._is_valid_path(path.strip())
                ]
                file_paths.extend(paths)
            elif self._is_valid_path(cleaned_line):
                file_paths.append(cleaned_line)

        return file_paths

    def _is_valid_path(self, path: str) -> bool:
        """Check if a string looks like a valid file path."""
        if not path:
            return False

        # Common path indicators
        if path.startswith(("/", ".", "~")):
            return True

        # Check for file extensions
        common_extensions = [
            ".py",
            ".js",
            ".ts",
            ".java",
            ".cpp",
            ".c",
            ".go",
            ".rs",
            ".json",
            ".yaml",
            ".yml",
            ".xml",
            ".html",
            ".css",
            ".md",
            ".txt",
            ".csv",
            ".xlsx",
        ]
        return any(path.endswith(ext) for ext in common_extensions)

    def reset(self):
        """Reset the agent state."""
        self.agent.reset()


def create_locator_agent(
    model_type: str = None,
    temperature: float = 0.0,
) -> LocatorAgent:
    """Factory function to create a LocatorAgent."""
    return LocatorAgent(
        model_type=model_type,
        temperature=temperature,
    )
