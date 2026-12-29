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
User prompt template for the Judge agent.

Provides the template for evaluating specific criteria with evidence.
"""


def get_judge_prompt(criteria: str, evidence: str) -> str:
    """
    Generate the user prompt for the Judge agent.

    Args:
        criteria: The requirement/criteria to evaluate
        evidence: The collected evidence for evaluation

    Returns:
        Formatted prompt string
    """
    return f"""
Provided below is relevant information about the project:

{evidence}

---

Kindly perform an evaluation of the following criteria:

**Criteria:** {criteria}

---

As per the guidelines, respond with either <SATISFIED> or <UNSATISFIED>,
followed by a concise justification that references specific elements from the project information,
such as code snippets, data samples, or output results.
"""
