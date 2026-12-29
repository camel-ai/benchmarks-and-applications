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
User prompt template for the Planner agent.

Provides the template for creating evaluation workflows.
"""


def get_planning_prompt(criteria: str, has_trajectory: bool = False) -> str:
    """
    Generate the user prompt for the Planner agent.

    Args:
        criteria: The criteria to create a plan for
        has_trajectory: Whether trajectory information is available

    Returns:
        Formatted prompt string
    """
    trajectory_note = ""
    if has_trajectory:
        trajectory_note = "\nNote: Execution trajectory is available - consider including [Trajectory] in the plan."

    return f"""
Create an evaluation workflow for the following criteria:

**Criteria:** {criteria}
{trajectory_note}

---

Select the most relevant actions from:
- [User Query] - Include original context
- [Workspace] - Analyze project structure
- [Locate] - Find relevant files
- [Read] - Read file contents
- [Search] - Search for code/text patterns
- [History] - Check past judgments
- [Trajectory] - Analyze execution steps (if available)

---

Output each selected action on a separate line in the format:
[Action] - Brief description of why this action is needed

Create an efficient workflow that gathers sufficient evidence while minimizing redundant actions.
"""
