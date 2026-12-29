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
Scoring prompt template for the Judge agent.

Provides a numeric scoring variant for benchmarking compatibility.
"""


def get_judge_scoring_prompt(criteria: str, evidence: str) -> str:
    """
    Generate a scoring prompt for the Judge agent.

    This variant asks for a 1-10 numeric score instead of SATISFIED/UNSATISFIED,
    making it compatible with benchmarking against other judges (GPT-4, Ollama, etc.)

    Args:
        criteria: The requirement/criteria to evaluate
        evidence: The collected evidence for evaluation

    Returns:
        Formatted prompt string requesting numeric score
    """
    return f"""
Provided below is relevant information about the project:

{evidence}

---

Kindly perform an evaluation of the following criteria:

**Criteria:** {criteria}

---

Please evaluate and assign a numeric score from 1 to 10, where:
- 1-2: Completely unsatisfactory, critical issues
- 3-4: Poor quality, major problems
- 5-6: Acceptable but with notable issues
- 7-8: Good quality, minor issues
- 9-10: Excellent quality, meets or exceeds expectations

Respond in the following format:
SCORE: [your numeric score from 1-10]

REASONING: [detailed justification referencing specific elements from the project information,
such as code snippets, data samples, or output results]

Important: Your response MUST start with "SCORE: N" where N is a number from 1 to 10.
"""
