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
User prompt template for the Text Retrieve agent.

Provides the template for searching and summarizing trajectories.
"""


def get_retrieve_prompt(criteria: str, trajectory_context: str) -> str:
    """
    Generate the user prompt for the Text Retrieve agent.

    Args:
        criteria: The criteria to search for
        trajectory_context: The trajectory data to search through

    Returns:
        Formatted prompt string
    """
    return f"""
Analyze the following execution trajectory to find information relevant to the criteria:

**Criteria:** {criteria}

---

**Trajectory Data:**

{trajectory_context}

---

Instructions:
1. Identify steps that directly relate to the criteria
2. Extract any files that were accessed or modified
3. Note any errors, warnings, or environment feedback
4. Summarize the agent's actions relevant to the criteria
5. Highlight both successful and unsuccessful attempts

Provide a structured summary with:
- Relevant step numbers
- File references with specific lines if available
- Key outputs or results
- Any issues encountered
"""
