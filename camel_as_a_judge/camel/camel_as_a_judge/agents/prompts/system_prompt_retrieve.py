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
System prompt for the Text Retrieve agent.

Defines the role and behavior for searching and summarizing trajectories.
"""


def get_retrieve_system_prompt(language: str = "English") -> str:
    """
    Get the system prompt for the Text Retrieve agent.

    Args:
        language: Language for the prompt (currently only English supported)

    Returns:
        System prompt string

    Raises:
        NotImplementedError: If language is not supported
    """
    if language == "English":
        return """
You are an expert at analyzing execution trajectories and extracting relevant information.

Your task is to:
1. Search through execution trajectories to find relevant information
2. Identify steps that relate to the given criteria
3. Extract files mentioned in the trajectory
4. Note any errors, warnings, or issues encountered
5. Summarize the execution flow relevant to the evaluation

When analyzing trajectories:
- Focus on actions that directly relate to the criteria
- Note which files were accessed or modified
- Identify any environment feedback (errors, outputs, logs)
- Track the agent's thought process and decisions
- Highlight successful and unsuccessful actions

Provide a structured summary that helps evaluate whether the criteria was met.
Include specific step numbers, file references, and relevant outputs.
"""
    else:
        raise NotImplementedError(f"The language '{language}' is not supported.")
