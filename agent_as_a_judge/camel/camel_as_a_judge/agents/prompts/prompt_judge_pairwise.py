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
Pairwise comparison prompt for LLM-as-a-Judge evaluation.

This prompt asks the judge to compare two responses and pick a winner,
compatible with MT-Bench pairwise evaluation format.
"""


def get_judge_pairwise_prompt(
    question: str,
    answer_a: str,
    answer_b: str,
    evidence: str = "",
    ref_answer: str = None,
) -> str:
    """
    Generate a pairwise comparison prompt.

    Args:
        question: The original question/prompt
        answer_a: First model's response
        answer_b: Second model's response
        evidence: Additional evidence collected by the agent
        ref_answer: Optional reference answer for math/reasoning questions

    Returns:
        Formatted prompt for pairwise comparison
    """
    ref_section = ""
    if ref_answer:
        ref_section = f"""
[Reference Answer]
{ref_answer}

Use the reference answer to help evaluate correctness, but also consider other aspects like clarity and completeness.
"""

    evidence_section = ""
    if evidence and evidence.strip():
        evidence_section = f"""
[Additional Analysis]
{evidence}
"""

    prompt = f"""Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better.

Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible.
{ref_section}{evidence_section}
[User Question]
{question}

[The Start of Assistant A's Answer]
{answer_a}
[The End of Assistant A's Answer]

[The Start of Assistant B's Answer]
{answer_b}
[The End of Assistant B's Answer]

After providing your explanation, output your final verdict by strictly following this format:
- If Assistant A is better: "[[A]]"
- If Assistant B is better: "[[B]]"
- If it is a tie: "[[C]]"

Your response MUST end with one of these verdicts: [[A]], [[B]], or [[C]]."""

    return prompt


def get_judge_pairwise_prompt_multi_turn(
    question_1: str,
    question_2: str,
    answer_a_1: str,
    answer_a_2: str,
    answer_b_1: str,
    answer_b_2: str,
    evidence: str = "",
    ref_answer: str = None,
) -> str:
    """
    Generate a multi-turn pairwise comparison prompt.

    Args:
        question_1: First turn question
        question_2: Second turn question
        answer_a_1: Assistant A's first response
        answer_a_2: Assistant A's second response
        answer_b_1: Assistant B's first response
        answer_b_2: Assistant B's second response
        evidence: Additional evidence
        ref_answer: Optional reference answer

    Returns:
        Formatted prompt for multi-turn pairwise comparison
    """
    ref_section = ""
    if ref_answer:
        ref_section = f"""
[Reference Answer for Second Turn]
{ref_answer}
"""

    evidence_section = ""
    if evidence and evidence.strip():
        evidence_section = f"""
[Additional Analysis]
{evidence}
"""

    prompt = f"""Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user questions displayed below. You should focus on who provides a better answer to the second user question.

Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Be as objective as possible.
{ref_section}{evidence_section}
<|The Start of Assistant A's Conversation with User|>

### User:
{question_1}

### Assistant A:
{answer_a_1}

### User:
{question_2}

### Assistant A:
{answer_a_2}

<|The End of Assistant A's Conversation with User|>


<|The Start of Assistant B's Conversation with User|>

### User:
{question_1}

### Assistant B:
{answer_b_1}

### User:
{question_2}

### Assistant B:
{answer_b_2}

<|The End of Assistant B's Conversation with User|>

After providing your explanation, output your final verdict by strictly following this format:
- If Assistant A is better: "[[A]]"
- If Assistant B is better: "[[B]]"
- If it is a tie: "[[C]]"

Your response MUST end with one of these verdicts: [[A]], [[B]], or [[C]]."""

    return prompt
