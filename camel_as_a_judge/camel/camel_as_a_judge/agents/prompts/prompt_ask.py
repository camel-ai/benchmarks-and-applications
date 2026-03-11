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
User prompt template for the Ask agent.

Provides the template for answering questions about code projects.
"""


def get_ask_prompt(question: str, context: str) -> str:
    """
    Generate the user prompt for the Ask agent.

    Args:
        question: The user's question
        context: Relevant context/evidence for answering

    Returns:
        Formatted prompt string
    """
    return f"""
Based on the following project information:

{context}

---

Please answer the following question:

**Question:** {question}

---

Provide a clear and accurate answer, referencing specific files, code sections,
or documentation when applicable. If the information is insufficient to fully
answer the question, state what additional information would be needed.
"""
