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
Generate judgments using full CamelJudgeAgent capabilities.

This script adapts CamelJudgeAgent (designed for code evaluation) to work with
MT-Bench by treating each question-answer pair as a "requirement" to judge.

Supports all three evaluation modes:
- single: Rate each answer on a 1-10 scale
- pairwise-baseline: Compare each model against a baseline (e.g., gpt-3.5-turbo)
- pairwise-all: Compare all pairs of models

Usage:
    # Single answer grading
    python gen_judgment_camel_full.py --judge-model gpt-4 --mode single --model-list vicuna-7b-v1.3

    # Pairwise against baseline
    python gen_judgment_camel_full.py --judge-model gpt-4 --mode pairwise-baseline --baseline-model gpt-3.5-turbo

    # Pairwise all pairs
    python gen_judgment_camel_full.py --judge-model gpt-4 --mode pairwise-all
"""

import argparse
import json
import time
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, List, Tuple
from tqdm import tqdm

# Import CAMEL judge
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent.parent))

from camel.camel_as_a_judge.judge import CamelJudgeAgent
from camel.camel_as_a_judge.config import JudgeConfig
from camel.camel_as_a_judge.agents.judge_agent import JudgeAgent

# Import data loading utilities
try:
    from fastchat.llm_judge.common import (
        load_questions,
        load_model_answers,
        get_model_list,
        NEED_REF_CATS,
    )
except ImportError:

    def load_questions(question_file, begin=None, end=None):
        questions = []
        with open(question_file, "r") as f:
            for line in f:
                questions.append(json.loads(line))
        if begin is not None and end is not None:
            return questions[begin:end]
        return questions

    def load_model_answers(answer_dir):
        answers = {}
        for answer_file in Path(answer_dir).glob("*.jsonl"):
            model_name = answer_file.stem
            model_answers = {}
            with open(answer_file, "r") as f:
                for line in f:
                    answer = json.loads(line)
                    model_answers[answer["question_id"]] = answer
            answers[model_name] = model_answers
        return answers

    def get_model_list(answer_dir):
        return [f.stem for f in Path(answer_dir).glob("*.jsonl")]

    NEED_REF_CATS = ["math", "reasoning"]


class MTBenchAdapter:
    """
    Adapter to use CamelJudgeAgent for MT-Bench evaluation.

    Creates temporary workspaces and instances to leverage CamelJudgeAgent's
    advanced capabilities (evidence collection, reasoning, etc.)

    Supports both single-answer scoring and pairwise comparison.
    """

    def __init__(self, judge_model: str, temperature: float = 0.2):
        """Initialize adapter with judge model."""
        self.judge_model = judge_model
        self.temperature = temperature
        self.temp_dir = Path(tempfile.mkdtemp(prefix="mtbench_eval_"))
        self.judge_dir = self.temp_dir / "judgments"
        self.judge_dir.mkdir(parents=True, exist_ok=True)

        # Create a shared JudgeAgent for pairwise comparisons
        self._judge_agent = None

    def __del__(self):
        """Cleanup temporary directories."""
        if hasattr(self, "temp_dir") and self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    @property
    def judge_agent(self) -> JudgeAgent:
        """Lazy-loaded judge agent for pairwise comparisons."""
        if self._judge_agent is None:
            from camel.camel_as_a_judge.models.model_factory import create_model

            model = create_model(
                model_type=self.judge_model,
                temperature=self.temperature,
            )
            self._judge_agent = JudgeAgent(model=model)
        return self._judge_agent

    def create_workspace_for_answer(
        self,
        question: str,
        answer: str,
        category: str,
        question_id: int,
        model_id: str,
    ) -> Path:
        """
        Create a temporary workspace containing the answer.

        This allows CamelJudgeAgent to analyze the answer as if it were code/content.
        """
        workspace = self.temp_dir / f"workspace_q{question_id}_{model_id}"
        workspace.mkdir(parents=True, exist_ok=True)

        # Write answer to file (as if it were generated code/content)
        answer_file = workspace / "answer.txt"
        with open(answer_file, "w") as f:
            f.write(f"# Question Category: {category}\n")
            f.write(f"# Question ID: {question_id}\n")
            f.write(f"# Model: {model_id}\n")
            f.write(f"\n## Question:\n{question}\n\n")
            f.write(f"## Answer:\n{answer}\n")

        return workspace

    def create_workspace_for_pair(
        self,
        question: str,
        answer_a: str,
        answer_b: str,
        category: str,
        question_id: int,
        model_a: str,
        model_b: str,
    ) -> Path:
        """
        Create a temporary workspace containing both answers for pairwise comparison.
        """
        workspace = self.temp_dir / f"workspace_q{question_id}_{model_a}_vs_{model_b}"
        workspace.mkdir(parents=True, exist_ok=True)

        # Write both answers
        with open(workspace / "question.txt", "w") as f:
            f.write(f"Category: {category}\n")
            f.write(f"Question ID: {question_id}\n\n")
            f.write(f"Question:\n{question}\n")

        with open(workspace / "answer_a.txt", "w") as f:
            f.write(f"Model: {model_a}\n\n")
            f.write(answer_a)

        with open(workspace / "answer_b.txt", "w") as f:
            f.write(f"Model: {model_b}\n\n")
            f.write(answer_b)

        return workspace

    def create_instance_for_evaluation(
        self,
        question: str,
        answer: str,
        category: str,
        question_id: int,
        ref_answer: str = None,
    ) -> Path:
        """
        Create instance file with requirements for evaluation.

        Converts MT-Bench question into a requirement that CamelJudgeAgent can judge.
        Now includes the answer directly in the criteria to ensure it's evaluated.
        """
        instance_file = self.judge_dir / f"instance_q{question_id}.json"

        # Create evaluation criteria with answer included
        if ref_answer and category in NEED_REF_CATS:
            criteria = f"""Evaluate whether the provided answer correctly addresses the following question:

Question: {question}

Reference Answer: {ref_answer}

Provided Answer:
{answer}

The answer should be evaluated on:
1. Correctness - Does it match the reference answer's key points?
2. Completeness - Are all important aspects covered?
3. Clarity - Is the explanation clear and understandable?
4. Accuracy - Are there any factual errors?

The file `answer.txt` in the workspace contains the full answer text for reference.

Rate the answer on a scale of 1-10 (1=completely wrong, 10=perfect answer) and explain your rating."""
        else:
            criteria = f"""Evaluate the quality of the provided answer to the following question:

Question: {question}

Provided Answer:
{answer}

Evaluate the answer on these criteria:
1. Helpfulness - Does it address the question effectively?
2. Relevance - Is it on-topic and appropriate?
3. Accuracy - Is the information correct?
4. Depth - Does it provide sufficient detail and insight?
5. Creativity - Is it original or insightful (if applicable)?
6. Clarity - Is it well-written and coherent?

The file `answer.txt` in the workspace contains the full answer text for reference.

Rate the answer on a scale of 1-10 (1=very poor, 10=excellent) and provide detailed reasoning for your rating."""

        instance_data = {
            "name": f"mtbench_q{question_id}",
            "question_id": question_id,
            "category": category,
            "query": question,
            "requirements": [
                {
                    "criteria": criteria,
                    "type": "quality_evaluation",
                }
            ],
        }

        with open(instance_file, "w") as f:
            json.dump(instance_data, f, indent=2)

        return instance_file

    def judge_single_answer(
        self,
        question: str,
        answer: str,
        category: str,
        question_id: int,
        model_id: str,
        turn: int,
        ref_answer: str = None,
    ) -> Dict[str, Any]:
        """
        Judge a single answer using full CamelJudgeAgent capabilities.
        """
        # Create workspace with answer
        workspace = self.create_workspace_for_answer(
            question=question,
            answer=answer,
            category=category,
            question_id=question_id,
            model_id=model_id,
        )

        # Create instance file with evaluation criteria
        instance_file = self.create_instance_for_evaluation(
            question=question,
            answer=answer,
            category=category,
            question_id=question_id,
            ref_answer=ref_answer,
        )

        # Create CamelJudgeAgent
        config = JudgeConfig(
            setting="gray_box",  # Full access to answer content
            planning="efficient (no planning)",  # Skip planning for speed
            model_type=self.judge_model,
            temperature=self.temperature,
            include_dirs=["."],
            exclude_dirs=[],
        )

        judge = CamelJudgeAgent(
            workspace=workspace,
            instance=instance_file,
            judge_dir=self.judge_dir,
            config=config,
            trajectory_file=None,
            use_workforce=False,
        )

        # Run evaluation using scoring method for benchmarking compatibility
        try:
            # Use score_requirement instead of check_requirement for numeric scoring
            # This ensures compatibility with GPT-4 and Ollama's 1-10 scale
            workflow = ["workspace", "locate", "read", "trajectory"]

            # Load instance data to extract criteria
            with open(instance_file, "r") as f:
                instance_data = json.load(f)

            # Extract criteria from first requirement
            criteria = instance_data["requirements"][0]["criteria"]

            result = judge.score_requirement(
                criteria=criteria,
                workflow=workflow,
                user_query=question,
            )

            if result:
                return {
                    "score": result.get("score", 5),
                    "judgment": result.get("reasoning", ""),
                    "satisfied": result.get("score", 5)
                    >= 7,  # Consider 7+ as satisfied
                    "llm_stats": result.get("llm_stats", {}),
                }
            else:
                return {
                    "score": 5,
                    "judgment": "Evaluation failed - no results returned",
                    "satisfied": False,
                    "llm_stats": {},
                }

        except Exception as e:
            print(f"Error judging Q{question_id}: {e}")
            return {
                "score": 5,
                "judgment": f"Evaluation error: {str(e)}",
                "satisfied": False,
                "llm_stats": {},
            }
        finally:
            # Cleanup workspace
            if workspace.exists():
                shutil.rmtree(workspace, ignore_errors=True)

    def judge_pairwise(
        self,
        question: str,
        answer_a: str,
        answer_b: str,
        category: str,
        question_id: int,
        model_a: str,
        model_b: str,
        turn: int,
        ref_answer: str = None,
        multi_turn: bool = False,
        question_2: str = None,
        answer_a_2: str = None,
        answer_b_2: str = None,
    ) -> Dict[str, Any]:
        """
        Judge a pair of answers using CamelJudgeAgent capabilities.

        This method:
        1. Creates a workspace with both answers
        2. Collects evidence using the toolkit
        3. Uses the JudgeAgent to compare and pick a winner

        Args:
            question: The user question
            answer_a: First model's response
            answer_b: Second model's response
            category: Question category
            question_id: Question ID
            model_a: First model name
            model_b: Second model name
            turn: Turn number (1 or 2)
            ref_answer: Optional reference answer
            multi_turn: Whether this is multi-turn evaluation
            question_2: Second turn question
            answer_a_2: First model's second response
            answer_b_2: Second model's second response

        Returns:
            Dictionary with winner, judgment, and stats
        """
        try:
            # Create workspace for the pair
            workspace = self.create_workspace_for_pair(
                question=question,
                answer_a=answer_a,
                answer_b=answer_b,
                category=category,
                question_id=question_id,
                model_a=model_a,
                model_b=model_b,
            )

            # Collect evidence using CamelJudgeAgent toolkit
            evidence = self._collect_pairwise_evidence(
                workspace=workspace,
                question=question,
                answer_a=answer_a,
                answer_b=answer_b,
                category=category,
            )

            # Use JudgeAgent for pairwise comparison
            if multi_turn and question_2 and answer_a_2 and answer_b_2:
                result = self.judge_agent.compare_pair(
                    question=question,
                    answer_a=answer_a,
                    answer_b=answer_b,
                    evidence=evidence,
                    ref_answer=ref_answer,
                    multi_turn=True,
                    question_2=question_2,
                    answer_a_2=answer_a_2,
                    answer_b_2=answer_b_2,
                )
            else:
                result = self.judge_agent.compare_pair(
                    question=question,
                    answer_a=answer_a,
                    answer_b=answer_b,
                    evidence=evidence,
                    ref_answer=ref_answer,
                )

            return {
                "winner": result["winner"],
                "judgment": result["judgment"],
                "llm_stats": {},
            }

        except Exception as e:
            print(f"Error in pairwise judgment Q{question_id}: {e}")
            import traceback

            traceback.print_exc()
            return {
                "winner": "error",
                "judgment": f"Evaluation error: {str(e)}",
                "llm_stats": {},
            }
        finally:
            # Cleanup workspace
            if "workspace" in locals() and workspace.exists():
                shutil.rmtree(workspace, ignore_errors=True)

    def _collect_pairwise_evidence(
        self,
        workspace: Path,
        question: str,
        answer_a: str,
        answer_b: str,
        category: str,
    ) -> str:
        """
        Collect evidence for pairwise comparison using CAMEL toolkit.

        This provides additional context for the judge to make better decisions.
        """
        evidence_parts = []

        # Add category context
        evidence_parts.append(f"Question Category: {category}")

        # Analyze answer characteristics
        len_a = len(answer_a.split())
        len_b = len(answer_b.split())
        evidence_parts.append("\nAnswer Length Analysis:")
        evidence_parts.append(f"  - Answer A: {len_a} words")
        evidence_parts.append(f"  - Answer B: {len_b} words")

        # Check for code blocks
        has_code_a = "```" in answer_a or "    " in answer_a
        has_code_b = "```" in answer_b or "    " in answer_b
        if has_code_a or has_code_b:
            evidence_parts.append("\nCode Content:")
            evidence_parts.append(f"  - Answer A contains code: {has_code_a}")
            evidence_parts.append(f"  - Answer B contains code: {has_code_b}")

        # Check for structured content (lists, headers)
        has_list_a = any(
            line.strip().startswith(("-", "*", "1.", "2."))
            for line in answer_a.split("\n")
        )
        has_list_b = any(
            line.strip().startswith(("-", "*", "1.", "2."))
            for line in answer_b.split("\n")
        )
        if has_list_a or has_list_b:
            evidence_parts.append("\nStructured Content:")
            evidence_parts.append(f"  - Answer A uses lists/structure: {has_list_a}")
            evidence_parts.append(f"  - Answer B uses lists/structure: {has_list_b}")

        # Category-specific hints
        if category in NEED_REF_CATS:
            evidence_parts.append(
                f"\nNote: This is a {category} question - accuracy is critical."
            )

        return "\n".join(evidence_parts)


def make_match_pairwise_baseline(
    questions: List[Dict],
    models: List[str],
    model_answers: Dict,
    baseline_model: str,
    ref_answers: Dict = None,
) -> List[Tuple]:
    """Create matches for pairwise-baseline mode."""
    matches = []
    for q in questions:
        q_id = q["question_id"]
        for model in models:
            if model == baseline_model:
                continue
            if q_id not in model_answers.get(model, {}):
                continue
            if q_id not in model_answers.get(baseline_model, {}):
                continue

            matches.append((q, model, baseline_model))

    return matches


def make_match_pairwise_all(
    questions: List[Dict],
    models: List[str],
    model_answers: Dict,
    ref_answers: Dict = None,
) -> List[Tuple]:
    """Create matches for pairwise-all mode."""
    matches = []
    for q in questions:
        q_id = q["question_id"]
        for i, model_a in enumerate(models):
            for model_b in models[i + 1 :]:
                if q_id not in model_answers.get(model_a, {}):
                    continue
                if q_id not in model_answers.get(model_b, {}):
                    continue

                matches.append((q, model_a, model_b))

    return matches


def main():
    parser = argparse.ArgumentParser(
        description="Generate judgments using full CamelJudgeAgent"
    )
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="Benchmark name",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gpt-4",
        help="Judge model",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="single",
        choices=["single", "pairwise-baseline", "pairwise-all"],
        help="Evaluation mode: single (1-10 score), pairwise-baseline (vs baseline), pairwise-all (all pairs)",
    )
    parser.add_argument(
        "--baseline-model",
        type=str,
        default="gpt-3.5-turbo",
        help="Baseline model for pairwise-baseline mode",
    )
    parser.add_argument(
        "--model-list",
        type=str,
        nargs="+",
        default=None,
        help="Models to evaluate",
    )
    parser.add_argument(
        "--first-n",
        type=int,
        help="Only evaluate first N questions",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Temperature for judge",
    )

    args = parser.parse_args()

    # Setup paths
    base_dir = Path(__file__).parent.parent.parent
    question_file = base_dir / f"data/{args.bench_name}/question.jsonl"
    answer_dir = base_dir / f"data/{args.bench_name}/model_answer"
    ref_answer_dir = base_dir / f"data/{args.bench_name}/reference_answer"
    judgment_dir = base_dir / f"data/{args.bench_name}/model_judgment"
    judgment_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading questions and answers...")
    questions = load_questions(str(question_file), None, None)
    if args.first_n:
        questions = questions[: args.first_n]

    model_answers = load_model_answers(str(answer_dir))
    ref_answers = (
        load_model_answers(str(ref_answer_dir)) if ref_answer_dir.exists() else {}
    )

    # Get models
    if args.model_list is None:
        models = get_model_list(str(answer_dir))
    else:
        models = args.model_list

    print(f"Models to evaluate: {models}")
    print(f"Mode: {args.mode}")

    # Create adapter
    print(f"Initializing CamelJudgeAgent adapter with {args.judge_model}...")
    adapter = MTBenchAdapter(
        judge_model=args.judge_model,
        temperature=args.temperature,
    )

    # Determine output file based on mode
    if args.mode == "single":
        output_file = judgment_dir / f"{args.judge_model}_single_camel_full.jsonl"
    else:
        output_file = judgment_dir / f"{args.judge_model}_pair_camel_full.jsonl"

    print(f"Output file: {output_file}")

    # Generate judgments based on mode
    if args.mode == "single":
        run_single_mode(
            adapter, questions, models, model_answers, ref_answers, args, output_file
        )
    else:
        run_pairwise_mode(
            adapter, questions, models, model_answers, ref_answers, args, output_file
        )

    # Cleanup
    del adapter

    print(f"\nDone! Judgments saved to: {output_file}")


def run_single_mode(
    adapter, questions, models, model_answers, ref_answers, args, output_file
):
    """Run single-answer grading mode."""
    print("\nGenerating single-answer judgments...")

    all_judgments = []

    for model in models:
        if model not in model_answers:
            print(f"Warning: No answers for model {model}")
            continue

        print(f"\nEvaluating model: {model}")

        for question in tqdm(questions, desc=f"Judging {model}"):
            q_id = question["question_id"]

            if q_id not in model_answers[model]:
                continue

            answer_data = model_answers[model][q_id]
            category = question["category"]

            # Get reference if needed
            ref_answer = None
            if category in NEED_REF_CATS and args.judge_model in ref_answers:
                ref_data = ref_answers[args.judge_model].get(q_id)
                if ref_data:
                    ref_answer = ref_data["choices"][0]["turns"][0]

            # Evaluate turn 1
            judgment_result = adapter.judge_single_answer(
                question=question["turns"][0],
                answer=answer_data["choices"][0]["turns"][0],
                category=category,
                question_id=q_id,
                model_id=model,
                turn=1,
                ref_answer=ref_answer,
            )

            judgment = {
                "question_id": q_id,
                "model": model,
                "judge": [args.judge_model, "single-camel-full-v1"],
                "user_prompt": question["turns"][0],
                "judgment": judgment_result["judgment"],
                "score": judgment_result["score"],
                "satisfied": judgment_result["satisfied"],
                "turn": 1,
                "tstamp": time.time(),
            }

            all_judgments.append(judgment)

            # Evaluate turn 2 if multi-turn
            if (
                len(question["turns"]) >= 2
                and len(answer_data["choices"][0]["turns"]) >= 2
            ):
                ref_answer_t2 = None
                if category in NEED_REF_CATS and args.judge_model in ref_answers:
                    ref_data = ref_answers[args.judge_model].get(q_id)
                    if ref_data and len(ref_data["choices"][0]["turns"]) >= 2:
                        ref_answer_t2 = ref_data["choices"][0]["turns"][1]

                judgment_result_t2 = adapter.judge_single_answer(
                    question=question["turns"][1],
                    answer=answer_data["choices"][0]["turns"][1],
                    category=category,
                    question_id=q_id,
                    model_id=model,
                    turn=2,
                    ref_answer=ref_answer_t2,
                )

                judgment_t2 = {
                    "question_id": q_id,
                    "model": model,
                    "judge": [args.judge_model, "single-camel-full-v1"],
                    "user_prompt": question["turns"][1],
                    "judgment": judgment_result_t2["judgment"],
                    "score": judgment_result_t2["score"],
                    "satisfied": judgment_result_t2["satisfied"],
                    "turn": 2,
                    "tstamp": time.time(),
                }

                all_judgments.append(judgment_t2)

    # Save judgments
    print(f"\nSaving {len(all_judgments)} judgments...")
    with open(output_file, "w") as f:
        for judgment in all_judgments:
            f.write(json.dumps(judgment) + "\n")

    print(f"Generated {len(all_judgments)} single-answer judgments.")


def run_pairwise_mode(
    adapter, questions, models, model_answers, ref_answers, args, output_file
):
    """Run pairwise comparison mode."""
    print(f"\nGenerating pairwise judgments ({args.mode})...")

    # Create matches based on mode
    if args.mode == "pairwise-baseline":
        matches = make_match_pairwise_baseline(
            questions, models, model_answers, args.baseline_model, ref_answers
        )
        print(f"Baseline model: {args.baseline_model}")
    else:  # pairwise-all
        matches = make_match_pairwise_all(questions, models, model_answers, ref_answers)

    print(f"Total matches to evaluate: {len(matches)}")

    all_judgments = []

    for question, model_1, model_2 in tqdm(matches, desc="Pairwise judging"):
        q_id = question["question_id"]
        category = question["category"]

        answer_1 = model_answers[model_1][q_id]
        answer_2 = model_answers[model_2][q_id]

        # Get reference if needed
        ref_answer = None
        if category in NEED_REF_CATS and args.judge_model in ref_answers:
            ref_data = ref_answers[args.judge_model].get(q_id)
            if ref_data:
                ref_answer = ref_data["choices"][0]["turns"][0]

        # Evaluate turn 1 - Position 1 (model_1 as A, model_2 as B)
        result_g1 = adapter.judge_pairwise(
            question=question["turns"][0],
            answer_a=answer_1["choices"][0]["turns"][0],
            answer_b=answer_2["choices"][0]["turns"][0],
            category=category,
            question_id=q_id,
            model_a=model_1,
            model_b=model_2,
            turn=1,
            ref_answer=ref_answer,
        )

        # Map winner back to model_1/model_2 format
        g1_winner = (
            result_g1["winner"]
            .replace("model_a", "model_1")
            .replace("model_b", "model_2")
        )

        # Evaluate turn 1 - Position 2 (swapped: model_2 as A, model_1 as B)
        result_g2 = adapter.judge_pairwise(
            question=question["turns"][0],
            answer_a=answer_2["choices"][0]["turns"][0],
            answer_b=answer_1["choices"][0]["turns"][0],
            category=category,
            question_id=q_id,
            model_a=model_2,
            model_b=model_1,
            turn=1,
            ref_answer=ref_answer,
        )

        # Map winner back (note: swapped positions)
        g2_winner_raw = result_g2["winner"]
        if g2_winner_raw == "model_a":
            g2_winner = "model_2"  # model_2 was in position A
        elif g2_winner_raw == "model_b":
            g2_winner = "model_1"  # model_1 was in position B
        else:
            g2_winner = g2_winner_raw  # tie or error

        judgment = {
            "question_id": q_id,
            "model_1": model_1,
            "model_2": model_2,
            "g1_winner": g1_winner,
            "g2_winner": g2_winner,
            "judge": [args.judge_model, "pair-camel-full-v1"],
            "g1_judgment": result_g1["judgment"],
            "g2_judgment": result_g2["judgment"],
            "turn": 1,
            "tstamp": time.time(),
        }

        all_judgments.append(judgment)

        # Evaluate turn 2 if multi-turn
        if len(question["turns"]) >= 2:
            has_turn2_1 = len(answer_1["choices"][0]["turns"]) >= 2
            has_turn2_2 = len(answer_2["choices"][0]["turns"]) >= 2

            if has_turn2_1 and has_turn2_2:
                ref_answer_t2 = None
                if category in NEED_REF_CATS and args.judge_model in ref_answers:
                    ref_data = ref_answers[args.judge_model].get(q_id)
                    if ref_data and len(ref_data["choices"][0]["turns"]) >= 2:
                        ref_answer_t2 = ref_data["choices"][0]["turns"][1]

                # Multi-turn evaluation - Position 1
                result_g1_t2 = adapter.judge_pairwise(
                    question=question["turns"][0],
                    answer_a=answer_1["choices"][0]["turns"][0],
                    answer_b=answer_2["choices"][0]["turns"][0],
                    category=category,
                    question_id=q_id,
                    model_a=model_1,
                    model_b=model_2,
                    turn=2,
                    ref_answer=ref_answer_t2,
                    multi_turn=True,
                    question_2=question["turns"][1],
                    answer_a_2=answer_1["choices"][0]["turns"][1],
                    answer_b_2=answer_2["choices"][0]["turns"][1],
                )

                g1_winner_t2 = (
                    result_g1_t2["winner"]
                    .replace("model_a", "model_1")
                    .replace("model_b", "model_2")
                )

                # Multi-turn evaluation - Position 2 (swapped)
                result_g2_t2 = adapter.judge_pairwise(
                    question=question["turns"][0],
                    answer_a=answer_2["choices"][0]["turns"][0],
                    answer_b=answer_1["choices"][0]["turns"][0],
                    category=category,
                    question_id=q_id,
                    model_a=model_2,
                    model_b=model_1,
                    turn=2,
                    ref_answer=ref_answer_t2,
                    multi_turn=True,
                    question_2=question["turns"][1],
                    answer_a_2=answer_2["choices"][0]["turns"][1],
                    answer_b_2=answer_1["choices"][0]["turns"][1],
                )

                g2_winner_raw_t2 = result_g2_t2["winner"]
                if g2_winner_raw_t2 == "model_a":
                    g2_winner_t2 = "model_2"
                elif g2_winner_raw_t2 == "model_b":
                    g2_winner_t2 = "model_1"
                else:
                    g2_winner_t2 = g2_winner_raw_t2

                judgment_t2 = {
                    "question_id": q_id,
                    "model_1": model_1,
                    "model_2": model_2,
                    "g1_winner": g1_winner_t2,
                    "g2_winner": g2_winner_t2,
                    "judge": [args.judge_model, "pair-camel-full-v1"],
                    "g1_judgment": result_g1_t2["judgment"],
                    "g2_judgment": result_g2_t2["judgment"],
                    "turn": 2,
                    "tstamp": time.time(),
                }

                all_judgments.append(judgment_t2)

    # Save judgments
    print(f"\nSaving {len(all_judgments)} pairwise judgments...")
    with open(output_file, "w") as f:
        for judgment in all_judgments:
            f.write(json.dumps(judgment) + "\n")

    print(f"Generated {len(all_judgments)} pairwise judgments.")


if __name__ == "__main__":
    main()
