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
User prompt template for the Locator agent.

Provides the template for locating relevant files.
"""


def get_locate_prompt(criteria: str, workspace_info: str) -> str:
    """
    Generate the user prompt for the Locator agent.

    Args:
        criteria: The criteria to find files for
        workspace_info: Information about the workspace structure

    Returns:
        Formatted prompt string
    """
    return f"""
Based on the following workspace structure:

{workspace_info}

---

Locate the most relevant files for evaluating this criteria:

**Criteria:** {criteria}

---

Instructions:
1. Identify files that are most likely to contain relevant information
2. Consider both source code and configuration files
3. Look for files with names matching key terms in the criteria
4. Include test files if the criteria relates to testing

List the file paths, one per line, starting with the most relevant.
Format each path with $ delimiters, e.g., $path/to/file.py$
Return at most 5 file paths.
"""
