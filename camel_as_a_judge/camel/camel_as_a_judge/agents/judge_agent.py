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
The main agent responsible for evaluating whether code outputs satisfy requirements.
"""

import logging
from typing import Dict, Any, Optional

from camel.agents import ChatAgent
from camel.messages import BaseMessage

from camel.camel_as_a_judge.models.model_factory import create_model
from camel.camel_as_a_judge.agents.prompts import (
    JUDGE_SYSTEM_PROMPT,
    get_judge_prompt,
    get_judge_scoring_prompt,
    get_judge_pairwise_prompt,
    get_judge_pairwise_prompt_multi_turn,
)


logger = logging.getLogger(__name__)


class JudgeAgent:
    """
    Agent responsible for making judgment decisions.

    Uses CAMEL's ChatAgent with the judge system prompt to evaluate
    whether evidence satisfies the given criteria.
    """

    def __init__(
        self,
        model_type: str = None,
        temperature: float = 0.2,
        model=None,
    ):
        """
        Initialize the Judge Agent.

        Args:
            model_type: The model type (defaults to DEFAULT_LLM env var)
            temperature: Temperature for generation
            model: Optional pre-created model instance
        """
        if model is None:
            model = create_model(
                model_type=model_type,
                temperature=temperature,
            )

        sys_msg = BaseMessage.make_assistant_message(
            role_name="Judge",
            content=JUDGE_SYSTEM_PROMPT,
        )

        self.agent = ChatAgent(
            system_message=sys_msg,
            model=model,
        )

    def judge(
        self,
        criteria: str,
        evidence: str,
        majority_vote: int = 1,
        critical_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Evaluate whether the evidence satisfies the criteria.

        Args:
            criteria: The requirement to evaluate
            evidence: The collected evidence
            majority_vote: Number of judgments to make (for voting)
            critical_threshold: Threshold for majority decision

        Returns:
            Dictionary with satisfied status, reasoning, and stats
        """
        prompt = get_judge_prompt(criteria, evidence)
        user_msg = BaseMessage.make_user_message(
            role_name="Evaluator",
            content=prompt,
        )

        responses = []
        judgments = []

        for _ in range(majority_vote):
            response = self.agent.step(user_msg)
            response_text = response.msgs[0].content if response.msgs else ""

            responses.append(response_text)
            judgments.append(self._parse_judgment(response_text))

        # Calculate majority vote
        satisfied_count = judgments.count(True)
        total_judges = len(judgments)
        is_satisfied = (satisfied_count / total_judges) >= critical_threshold

        return {
            "satisfied": is_satisfied,
            "reason": responses[0] if responses else "",
            "all_responses": responses,
            "votes": {
                "satisfied": satisfied_count,
                "unsatisfied": total_judges - satisfied_count,
            },
        }

    def _parse_judgment(self, response: str) -> bool:
        """Parse the judgment response to determine satisfaction."""
        return "<SATISFIED>" in response.upper()

    def score(
        self,
        criteria: str,
        evidence: str,
        majority_vote: int = 1,
    ) -> Dict[str, Any]:
        """
        Evaluate and provide a numeric score (1-10) instead of satisfied/unsatisfied.

        This method is designed for benchmarking compatibility with other judges
        that use numeric scoring (e.g., GPT-4, Ollama judges).

        Args:
            criteria: The requirement to evaluate
            evidence: The collected evidence
            majority_vote: Number of judgments to make (for voting)

        Returns:
            Dictionary with score (1-10), reasoning, and stats
        """

        prompt = get_judge_scoring_prompt(criteria, evidence)
        user_msg = BaseMessage.make_user_message(
            role_name="Evaluator",
            content=prompt,
        )

        responses = []
        scores = []

        for _ in range(majority_vote):
            response = self.agent.step(user_msg)
            response_text = response.msgs[0].content if response.msgs else ""

            responses.append(response_text)
            parsed_score = self._parse_score(response_text)
            if parsed_score is not None:
                scores.append(parsed_score)

        # Calculate average score if multiple votes
        if scores:
            final_score = int(round(sum(scores) / len(scores)))
        else:
            # Fallback if parsing fails
            logger.warning("Failed to parse score from response, using default 5")
            final_score = 5

        # Ensure score is in valid range
        final_score = max(1, min(10, final_score))

        return {
            "score": final_score,
            "reasoning": responses[0] if responses else "",
            "all_responses": responses,
            "all_scores": scores,
        }

    def _parse_score(self, response: str) -> Optional[int]:
        """
        Parse the numeric score from the response.

        Looks for patterns like:
        - SCORE: 8
        - Score: 7
        - 8/10
        - Rating: 9

        Args:
            response: The LLM response text

        Returns:
            Parsed score (1-10) or None if parsing fails
        """
        import re

        # Pattern 1: "SCORE: N" or "Score: N"
        match = re.search(r"SCORE:\s*(\d+)", response, re.IGNORECASE)
        if match:
            score = int(match.group(1))
            return max(1, min(10, score))

        # Pattern 2: "Rating: N"
        match = re.search(r"Rating:\s*(\d+)", response, re.IGNORECASE)
        if match:
            score = int(match.group(1))
            return max(1, min(10, score))

        # Pattern 3: "N/10"
        match = re.search(r"(\d+)\s*/\s*10", response)
        if match:
            score = int(match.group(1))
            return max(1, min(10, score))

        # Pattern 4: "N out of 10"
        match = re.search(r"(\d+)\s+out of\s+10", response, re.IGNORECASE)
        if match:
            score = int(match.group(1))
            return max(1, min(10, score))

        return None

    def compare_pair(
        self,
        question: str,
        answer_a: str,
        answer_b: str,
        evidence: str = "",
        ref_answer: str = None,
        multi_turn: bool = False,
        question_2: str = None,
        answer_a_2: str = None,
        answer_b_2: str = None,
        majority_vote: int = 1,
    ) -> Dict[str, Any]:
        """
        Compare two responses and determine a winner.

        This method is designed for pairwise evaluation, compatible with
        MT-Bench pairwise format.

        Args:
            question: The user question (first turn for multi-turn)
            answer_a: First model's response (first turn)
            answer_b: Second model's response (first turn)
            evidence: Additional evidence collected by the agent
            ref_answer: Optional reference answer
            multi_turn: Whether this is a multi-turn evaluation
            question_2: Second turn question (for multi-turn)
            answer_a_2: First model's second response (for multi-turn)
            answer_b_2: Second model's second response (for multi-turn)
            majority_vote: Number of judgments for voting

        Returns:
            Dictionary with winner ("model_a", "model_b", or "tie"),
            judgment text, and stats
        """

        # Generate appropriate prompt
        if multi_turn and question_2 and answer_a_2 and answer_b_2:
            prompt = get_judge_pairwise_prompt_multi_turn(
                question_1=question,
                question_2=question_2,
                answer_a_1=answer_a,
                answer_a_2=answer_a_2,
                answer_b_1=answer_b,
                answer_b_2=answer_b_2,
                evidence=evidence,
                ref_answer=ref_answer,
            )
        else:
            prompt = get_judge_pairwise_prompt(
                question=question,
                answer_a=answer_a,
                answer_b=answer_b,
                evidence=evidence,
                ref_answer=ref_answer,
            )

        user_msg = BaseMessage.make_user_message(
            role_name="Evaluator",
            content=prompt,
        )

        responses = []
        winners = []

        for _ in range(majority_vote):
            response = self.agent.step(user_msg)
            response_text = response.msgs[0].content if response.msgs else ""

            responses.append(response_text)
            winner = self._parse_pairwise_winner(response_text)
            winners.append(winner)

        # Calculate majority vote
        from collections import Counter

        vote_counts = Counter(winners)
        final_winner = vote_counts.most_common(1)[0][0]

        return {
            "winner": final_winner,
            "judgment": responses[0] if responses else "",
            "all_responses": responses,
            "votes": dict(vote_counts),
        }

    def _parse_pairwise_winner(self, response: str) -> str:
        """
        Parse the winner from a pairwise comparison response.

        Looks for patterns like [[A]], [[B]], [[C]] at the end of the response.

        Args:
            response: The LLM response text

        Returns:
            "model_a", "model_b", or "tie"
        """
        import re

        # Look for verdict pattern
        # Try to find the last occurrence of [[A]], [[B]], or [[C]]
        matches = re.findall(r"\[\[([ABC])\]\]", response, re.IGNORECASE)

        if matches:
            verdict = matches[-1].upper()
            if verdict == "A":
                return "model_a"
            elif verdict == "B":
                return "model_b"
            else:  # C = tie
                return "tie"

        # Fallback: look for other patterns
        response_lower = response.lower()

        # Check for explicit mentions
        if "assistant a is better" in response_lower or "a is better" in response_lower:
            return "model_a"
        elif (
            "assistant b is better" in response_lower or "b is better" in response_lower
        ):
            return "model_b"
        elif "tie" in response_lower or "both are equal" in response_lower:
            return "tie"

        # Default to tie if parsing fails
        logger.warning("Failed to parse pairwise winner, defaulting to tie")
        return "tie"

    def reset(self):
        """Reset the agent state."""
        self.agent.reset()

    def ask(self, question: str, evidence: str) -> str:
        """
        Answer a question based on the provided evidence.

        Args:
            question: The question to answer
            evidence: The context/evidence to use

        Returns:
            The agent's response
        """
        prompt = f"""
Based on the following evidence:
{evidence}

Please answer this question:
{question}
"""
        user_msg = BaseMessage.make_user_message(
            role_name="User",
            content=prompt,
        )

        response = self.agent.step(user_msg)
        return response.msgs[0].content if response.msgs else ""


def create_judge_agent(
    model_type: str = None,
    temperature: float = 0.2,
) -> JudgeAgent:
    """Factory function to create a JudgeAgent."""
    return JudgeAgent(
        model_type=model_type,
        temperature=temperature,
    )
