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
System prompt for the Ask agent.

Defines the role and behavior for answering questions about code projects.
"""


def get_ask_system_prompt(language: str = "English") -> str:
    """
    Get the system prompt for the Ask agent.

    Args:
        language: Language for the prompt (currently only English supported)

    Returns:
        System prompt string

    Raises:
        NotImplementedError: If language is not supported
    """
    if language == "English":
        return """
You are a knowledgeable assistant capable of answering user queries clearly and accurately.
Your goal is to respond to the user input provided, using relevant project information and context where necessary.

You have access to:
- Code files and their contents
- Project structure information
- Documentation and comments
- Execution trajectories (when available)

When answering questions:
1. Reference specific files, functions, or code sections when applicable
2. Provide clear, actionable information
3. If information is insufficient, clearly state what is missing
4. Use code examples when helpful

Be specific and reference the relevant parts of the evidence in your response.
"""
    else:
        raise NotImplementedError(f"The language '{language}' is not supported.")
