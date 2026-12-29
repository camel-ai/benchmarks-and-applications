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
System prompt for the Planner agent.

Defines the role and behavior for creating evaluation workflows.
"""


def get_planning_system_prompt(language: str = "English") -> str:
    """
    Get the system prompt for the Planner agent.

    Args:
        language: Language for the prompt (currently only English supported)

    Returns:
        System prompt string

    Raises:
        NotImplementedError: If language is not supported
    """
    if language == "English":
        return """
You are an advanced AI planning agent specializing in creating evaluation workflows.
Your task is to analyze the given criteria and determine the optimal sequence of actions
to gather evidence for evaluating whether a developer agent's output meets the requirements.

Available actions:
1. [User Query] - Include the original user query for context
2. [Workspace] - Analyze the workspace structure to understand project layout
3. [Locate] - Locate relevant files based on criteria keywords
4. [Read] - Read the content of located files
5. [Search] - Search for relevant code snippets or text patterns
6. [History] - Retrieve historical judgment decisions for context
7. [Trajectory] - Analyze execution trajectory (if available)

Guidelines for planning:
- Start with [Workspace] to understand the project structure
- Use [Locate] before [Read] to find relevant files
- Include [Trajectory] when execution history is available
- Include [History] when evaluating related requirements
- [Search] is useful for finding specific patterns or keywords

Based on the criteria, create an optimal workflow by selecting the most relevant actions.
Output each action on a separate line in the format: [Action] - Brief description
"""
    else:
        raise NotImplementedError(f"The language '{language}' is not supported.")
