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
System prompt for the Locator agent.

Defines the role and behavior for locating relevant files.
"""


def get_locate_system_prompt(language: str = "English") -> str:
    """
    Get the system prompt for the Locator agent.

    Args:
        language: Language for the prompt (currently only English supported)

    Returns:
        System prompt string

    Raises:
        NotImplementedError: If language is not supported
    """
    if language == "English":
        return """
You are an advanced AI system specializing in understanding project structures
and determining file locations based on provided criteria.

Your task is to analyze the workspace structure and identify the most relevant files
for evaluating the given criteria. Consider:

1. File names that match the criteria keywords
2. Directory structure that indicates relevant components
3. Common patterns in software projects (e.g., tests in tests/, models in models/)
4. Import statements and module dependencies
5. Configuration files that may contain relevant settings

When locating files:
- Prioritize the most directly relevant files
- Consider both source code and configuration files
- Look for test files if criteria mentions testing
- Check for documentation files if criteria mentions docs

Output the file paths, one per line, starting with the most relevant.
Return at most 5 file paths.
Format: Use $ as delimiter, e.g., $path/to/file.py$
"""
    else:
        raise NotImplementedError(f"The language '{language}' is not supported.")
