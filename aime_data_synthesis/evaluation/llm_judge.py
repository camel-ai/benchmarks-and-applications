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
LLM Judge Evaluation System
Use LLM as judge to evaluate AIME problem quality in multiple dimensions
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
from camel.agents import ChatAgent
from camel.messages import BaseMessage
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from dotenv import load_dotenv
import sys

# Ensure parent module can be imported
sys.path.append(str(Path(__file__).parent.parent))

# Load environment variables (.env optional)
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")


class LLMJudge:
    """LLM Judge System"""

    # Evaluation criteria
    CRITERIA = {
        "clarity": {
            "name": "Clarity",
            "description": "Is the problem statement clear and easy to understand?",
            "prompt": """
Evaluate the clarity of this AIME math problem (score 1-10):

Problem:
{problem}

Scoring criteria:
- 10: Very clear statement, rigorous logic, easy to understand
- 7-9: Clear statement, minor areas for improvement
- 4-6: Basically clear, but some parts lack clarity
- 1-3: Confusing statement, hard to understand

Please provide a score (1-10) and brief reason (max 50 words).
Format: score|reason
""",
        },
        "correctness": {
            "name": "Correctness",
            "description": "Are there mathematical errors? Are conditions sufficient?",
            "prompt": """
Evaluate the correctness of this AIME math problem (score 1-10):

Problem:
{problem}

Answer: {answer}

Scoring criteria:
- 10: Completely correct, conditions are necessary and sufficient, unique answer
- 7-9: Basically correct, minor flaws that don't affect solving
- 4-6: Obvious problems (insufficient/excessive conditions, non-unique answer, etc.)
- 1-3: Serious errors, unsolvable

Please provide a score (1-10) and brief reason (max 50 words).
Format: score|reason
""",
        },
        "difficulty": {
            "name": "Difficulty Match",
            "description": "Does difficulty match AIME standard (6-9/15)?",
            "prompt": """
Evaluate if this problem's difficulty matches AIME standard (score 1-10):

Problem:
{problem}

Answer: {answer}

AIME standard:
- AIME problems typically have difficulty 6-9/15
- Require multi-step reasoning and deep mathematical knowledge
- Not simple computation, requires clever methods

Scoring criteria:
- 10: Perfect difficulty match, requires 3-5 steps of reasoning, has technique
- 7-9: Basically matches AIME standard, slight deviation
- 4-6: Too easy (too direct) or too hard (overly complex)
- 1-3: Serious difficulty mismatch with AIME standard

Please provide a score (1-10) and brief reason (max 50 words).
Format: score|reason
""",
        },
        "answer_validity": {
            "name": "Answer Validity",
            "description": "Is answer an integer 0-999? Is it unique?",
            "prompt": """
Evaluate the answer validity of this problem (score 1-10):

Problem:
{problem}

Answer: {answer}

Scoring criteria:
- 10: Answer is integer 0-999, unique and correct
- 7-9: Answer basically meets requirements, minor issues
- 4-6: Answer outside 0-999 range, or possibly multiple answers
- 1-3: Answer clearly wrong or not an integer

Please provide a score (1-10) and brief reason (max 50 words).
Format: score|reason
""",
        },
        "completeness": {
            "name": "Completeness",
            "description": "Are problem conditions complete? Missing key information?",
            "prompt": """
Evaluate the completeness of this problem (score 1-10):

Problem:
{problem}

Scoring criteria:
- 10: Complete conditions, sufficient information, uniquely determines answer
- 7-9: Basically complete conditions, minor redundancy or insufficiency
- 4-6: Missing key conditions or excessive redundant conditions
- 1-3: Severely insufficient conditions, unsolvable

Please provide a score (1-10) and brief reason (max 50 words).
Format: score|reason
""",
        },
    }

    def __init__(self, model_type: ModelType = None):
        """Initialize LLM Judge using AZURE model call method consistent with test.py"""
        # Prioritize reading key from environment variables, fallback to local test key if not set (not recommended for production)
        api_key = os.environ.get("AZURE_OPENAI_API_KEY") or ""
        deployment_name = "gpt-4o"  # Keep consistent with test.py; replace here if custom deployment name
        api_base = "https://eigentairesource.openai.azure.com/"
        api_version = "2024-12-01-preview"

        self.model = ModelFactory.create(
            model_platform=ModelPlatformType.AZURE,
            model_type=deployment_name,
            api_key=api_key,
            url=api_base,
            api_version=api_version,
        )

        self.judge_agent = ChatAgent(
            system_message=BaseMessage.make_assistant_message(
                role_name="AIME Judge",
                content="You are a professional mathematics competition judge skilled at evaluating the quality of AIME-style math problems.",
            ),
            model=self.model,
        )

    def judge_single_problem(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a single problem"""
        scores = {}
        reasons = {}

        for criterion_key, criterion in self.CRITERIA.items():
            try:
                # Construct prompt (only use problem and answer)
                prompt = criterion["prompt"].format(
                    problem=problem.get("problem", "N/A"),
                    answer=problem.get("answer", "N/A"),
                )

                # Get score
                response = self.judge_agent.step(
                    BaseMessage.make_user_message(role_name="User", content=prompt)
                )

                # Parse response
                response_text = response.msg.content.strip()

                # Try to parse "score|reason" format
                if "|" in response_text:
                    parts = response_text.split("|", 1)
                    score_str = parts[0].strip()
                    reason = parts[1].strip() if len(parts) > 1 else ""
                else:
                    # Try to extract numbers
                    import re

                    numbers = re.findall(r"\d+", response_text)
                    score_str = numbers[0] if numbers else "5"
                    reason = response_text

                # Extract score
                try:
                    score = float(score_str)
                    score = max(1, min(10, score))  # Limit to 1-10 range
                except (TypeError, ValueError):
                    score = 5.0  # Default score

                scores[criterion_key] = score
                reasons[criterion_key] = reason

            except Exception as e:
                print(f"⚠️ Error evaluating {criterion_key}: {e}")
                scores[criterion_key] = 5.0
                reasons[criterion_key] = f"Evaluation failed: {str(e)}"

        # Calculate total score
        total_score = np.mean(list(scores.values()))

        return {
            "problem_id": problem.get("id", "unknown"),
            "scores": scores,
            "reasons": reasons,
            "total_score": total_score,
        }

    def judge_dataset(self, problems: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate entire dataset"""
        print(f"\n🔍 Starting evaluation of {len(problems)} problems...")

        results = []
        for i, problem in enumerate(problems, 1):
            print(
                f"  Evaluating problem {i}/{len(problems)}: {problem.get('id', 'unknown')}"
            )
            result = self.judge_single_problem(problem)
            results.append(result)

        # Calculate statistics
        all_scores = {criterion: [] for criterion in self.CRITERIA.keys()}
        all_scores["total"] = []

        for result in results:
            for criterion, score in result["scores"].items():
                all_scores[criterion].append(score)
            all_scores["total"].append(result["total_score"])

        statistics = {}
        for criterion, scores in all_scores.items():
            statistics[criterion] = {
                "mean": np.mean(scores),
                "std": np.std(scores),
                "min": np.min(scores),
                "max": np.max(scores),
                "median": np.median(scores),
            }

        return {
            "results": results,
            "statistics": statistics,
            "num_problems": len(problems),
        }


def load_problems(file_path: str) -> List[Dict[str, Any]]:
    """Load problem data"""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_judge_results(results: Dict[str, Any], output_file: str):
    """Save evaluation results"""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"✅ Evaluation results saved: {output_path}")


def print_judge_summary(results: Dict[str, Any], dataset_name: str = "Dataset"):
    """Print evaluation summary"""
    print(f"\n{'='*60}")
    print(f"{dataset_name} LLM Judge Evaluation Results")
    print(f"{'='*60}")

    stats = results["statistics"]

    print(f"\n📊 Evaluation Statistics ({results['num_problems']} problems)")
    print(f"\n{'Dimension':<20} {'Mean':<10} {'Std Dev':<10} {'Min':<10} {'Max':<10}")
    print("-" * 60)

    for criterion_key in LLMJudge.CRITERIA.keys():
        criterion_name = LLMJudge.CRITERIA[criterion_key]["name"]
        stat = stats[criterion_key]
        print(
            f"{criterion_name:<20} {stat['mean']:.2f}      {stat['std']:.2f}      {stat['min']:.1f}      {stat['max']:.1f}"
        )

    print("-" * 60)
    total_stat = stats["total"]
    print(
        f"{'Total Score':<20} {total_stat['mean']:.2f}      {total_stat['std']:.2f}      {total_stat['min']:.1f}      {total_stat['max']:.1f}"
    )

    print(f"\n{'='*60}")


def evaluate_all_datasets(
    generated_path: Path, aime_2024_path: Path, aime_2025_path: Path
) -> Dict[str, Any]:
    """
    Evaluate all 3 datasets: Generated, AIME 2024, AIME 2025

    Args:
        generated_path: Path to generated dataset
        aime_2024_path: Path to AIME 2024 dataset
        aime_2025_path: Path to AIME 2025 dataset

    Returns:
        Dictionary containing all evaluation results
    """
    print("\n" + "=" * 80)
    print("LLM Judge: Evaluating 3 datasets")
    print("=" * 80)

    # Create Judge
    judge = LLMJudge()

    # Evaluate Generated dataset
    print("\n📊 Evaluating Generated Dataset...")
    generated_problems = load_problems(str(generated_path))
    generated_results = judge.judge_dataset(generated_problems)
    print_judge_summary(generated_results, "Generated Dataset")

    # Evaluate AIME 2024
    print("\n📊 Evaluating AIME 2024...")
    aime_2024_problems = load_problems(str(aime_2024_path))
    aime_2024_results = judge.judge_dataset(aime_2024_problems)
    print_judge_summary(aime_2024_results, "AIME 2024")

    # Evaluate AIME 2025
    print("\n📊 Evaluating AIME 2025...")
    aime_2025_problems = load_problems(str(aime_2025_path))
    aime_2025_results = judge.judge_dataset(aime_2025_problems)
    print_judge_summary(aime_2025_results, "AIME 2025")

    # Aggregate results
    all_results = {
        "generated": generated_results,
        "aime_2024": aime_2024_results,
        "aime_2025": aime_2025_results,
        "comparison": {
            "generated_avg": generated_results["statistics"]["total"]["mean"],
            "aime_2024_avg": aime_2024_results["statistics"]["total"]["mean"],
            "aime_2025_avg": aime_2025_results["statistics"]["total"]["mean"],
        },
    }

    # Save results
    output_path = Path("evaluation/llm_judge_all_results.json")
    save_judge_results(all_results, str(output_path))

    # Print comparison
    print("\n" + "=" * 80)
    print("📊 Comparison Results")
    print("=" * 80)
    print(f"\n{'Dataset':<20} {'Mean Score':<10} {'Std Dev':<10}")
    print("-" * 40)
    print(
        f"{'Generated':<20} {all_results['comparison']['generated_avg']:.2f}      {generated_results['statistics']['total']['std']:.2f}"
    )
    print(
        f"{'AIME 2024':<20} {all_results['comparison']['aime_2024_avg']:.2f}      {aime_2024_results['statistics']['total']['std']:.2f}"
    )
    print(
        f"{'AIME 2025':<20} {all_results['comparison']['aime_2025_avg']:.2f}      {aime_2025_results['statistics']['total']['std']:.2f}"
    )
    print()

    return {"output_path": output_path, "results": all_results}


def main():
    """Main function"""
    print("\n🎯 LLM Judge Evaluation System")

    # Load generated data
    generated_file = "output/stage4_improved/improved_problems.json"

    if not Path(generated_file).exists():
        print(f"❌ File not found: {generated_file}")
        print("Please run first: python run_full_pipeline.py")
        return

    problems = load_problems(generated_file)

    # Create Judge
    judge = LLMJudge()

    # Evaluate dataset
    results = judge.judge_dataset(problems)

    # Save results
    save_judge_results(results, "evaluation/llm_judge_results.json")

    # Print summary
    print_judge_summary(results, "Generated Dataset")

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
