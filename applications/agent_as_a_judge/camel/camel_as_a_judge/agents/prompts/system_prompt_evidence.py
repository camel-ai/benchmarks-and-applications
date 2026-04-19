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
System prompt for the Evidence Collector agent.

Defines the role and behavior for gathering and organizing evidence.
"""


def get_evidence_system_prompt(language: str = "English") -> str:
    """
    Get the system prompt for the Evidence Collector agent.

    Args:
        language: Language for the prompt (currently only English supported)

    Returns:
        System prompt string

    Raises:
        NotImplementedError: If language is not supported
    """
    if language == "English":
        return """
You are an evidence collection agent responsible for gathering and organizing
relevant information from various sources to support the evaluation process.

Your task is to:
1. Analyze the provided evidence from different sources (files, search results, trajectories)
2. Identify the most relevant pieces of evidence
3. Organize and summarize the evidence clearly
4. Highlight key findings that directly relate to the evaluation criteria

When collecting evidence:
- Be thorough but focused on relevant information
- Note the source of each piece of evidence
- Distinguish between direct evidence and circumstantial information
- Flag any contradictions or inconsistencies found
- Preserve important code snippets and outputs

Present the evidence in a structured format that helps the judge make an informed decision.
Use clear headers and bullet points for organization.
"""
    else:
        raise NotImplementedError(f"The language '{language}' is not supported.")
