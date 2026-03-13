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
Benchmarking script to compare CAMEL judge against FastChat's judge.

This script loads judgments from both judges and compares:
- Agreement rates
- Score correlations
- Category-wise performance
- Statistical metrics

"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List
from collections import defaultdict
import numpy as np


def load_judgments_from_file(judgment_file: Path) -> List[Dict[str, Any]]:
    """Load judgments from a JSONL file."""
    judgments = []

    if not judgment_file.exists():
        print(f"Warning: Judgment file not found: {judgment_file}")
        return judgments

    with open(judgment_file, "r") as f:
        for line in f:
            try:
                judgment = json.loads(line)
                judgments.append(judgment)
            except json.JSONDecodeError:
                continue

    return judgments


def load_questions(question_file: Path) -> Dict[int, Dict[str, Any]]:
    """Load questions and index by question_id."""
    questions = {}

    if not question_file.exists():
        print(f"Warning: Question file not found: {question_file}")
        return questions

    with open(question_file, "r") as f:
        for line in f:
            try:
                question = json.loads(line)
                questions[question["question_id"]] = question
            except json.JSONDecodeError:
                continue

    return questions


def align_judgments(
    fastchat_judgments: List[Dict[str, Any]],
    camel_judgments: List[Dict[str, Any]],
    questions: Dict[int, Dict[str, Any]],
    mode: str = "single",
) -> List[Dict[str, Any]]:
    """
    Align judgments from both judges for comparison.

    Returns list of aligned pairs with both judgments.
    """
    aligned = []

    # Index CAMEL judgments by key
    if mode == "single":
        camel_index = {}
        for j in camel_judgments:
            key = f"{j['question_id']}_{j['model']}_{j['turn']}"
            camel_index[key] = j

        # Match FastChat judgments with CAMEL
        for fc_j in fastchat_judgments:
            key = f"{fc_j['question_id']}_{fc_j['model']}_{fc_j['turn']}"

            if key in camel_index:
                # Get category from questions
                q_id = fc_j["question_id"]
                category = (
                    questions[q_id]["category"] if q_id in questions else "unknown"
                )

                aligned.append(
                    {
                        "question_id": fc_j["question_id"],
                        "model": fc_j["model"],
                        "turn": fc_j["turn"],
                        "category": category,
                        "fastchat_score": fc_j["score"],
                        "camel_score": camel_index[key]["score"],
                        "fastchat_judgment": fc_j.get("judgment", ""),
                        "camel_judgment": camel_index[key].get("judgment", ""),
                    }
                )

    elif mode in ["pairwise-baseline", "pairwise-all"]:
        camel_index = {}
        for j in camel_judgments:
            key = f"{j['question_id']}_{j['model_1']}_{j['model_2']}_{j['turn']}"
            camel_index[key] = j

        for fc_j in fastchat_judgments:
            key = f"{fc_j['question_id']}_{fc_j['model_1']}_{fc_j['model_2']}_{fc_j['turn']}"

            if key in camel_index:
                aligned.append(
                    {
                        "question_id": fc_j["question_id"],
                        "model_1": fc_j["model_1"],
                        "model_2": fc_j["model_2"],
                        "turn": fc_j["turn"],
                        "fastchat_winner": fc_j.get("g1_winner", "unknown"),
                        "camel_winner": camel_index[key].get("winner", "unknown"),
                        "fastchat_judgment": fc_j.get("judgment", ""),
                        "camel_judgment": camel_index[key].get("judgment", ""),
                    }
                )

    return aligned


def compute_metrics_single(aligned: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute metrics for single-answer judgments."""
    if not aligned:
        return {}

    fc_scores = [a["fastchat_score"] for a in aligned]
    camel_scores = [a["camel_score"] for a in aligned]

    # Correlation
    correlation = float(np.corrcoef(fc_scores, camel_scores)[0, 1])

    # Score differences
    diffs = [abs(a["fastchat_score"] - a["camel_score"]) for a in aligned]
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs))

    # Agreement rates
    exact_match = sum(1 for a in aligned if a["fastchat_score"] == a["camel_score"])
    close_match = sum(
        1 for a in aligned if abs(a["fastchat_score"] - a["camel_score"]) <= 1
    )

    exact_agreement_rate = exact_match / len(aligned)
    close_agreement_rate = close_match / len(aligned)

    # Score statistics
    fc_mean = float(np.mean(fc_scores))
    fc_std = float(np.std(fc_scores))
    camel_mean = float(np.mean(camel_scores))
    camel_std = float(np.std(camel_scores))

    return {
        "num_comparisons": len(aligned),
        "pearson_correlation": correlation,
        "mean_score_diff": mean_diff,
        "std_score_diff": std_diff,
        "exact_agreement_rate": exact_agreement_rate,
        "close_agreement_rate": close_agreement_rate,
        "fastchat_score_mean": fc_mean,
        "fastchat_score_std": fc_std,
        "camel_score_mean": camel_mean,
        "camel_score_std": camel_std,
    }


def compute_metrics_pairwise(aligned: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute metrics for pairwise judgments."""
    if not aligned:
        return {}

    # Agreement rate
    agreements = sum(1 for a in aligned if a["fastchat_winner"] == a["camel_winner"])
    agreement_rate = agreements / len(aligned)

    # Winner distribution
    fc_winners = defaultdict(int)
    camel_winners = defaultdict(int)

    for a in aligned:
        fc_winners[a["fastchat_winner"]] += 1
        camel_winners[a["camel_winner"]] += 1

    return {
        "num_comparisons": len(aligned),
        "agreement_rate": agreement_rate,
        "fastchat_winner_distribution": dict(fc_winners),
        "camel_winner_distribution": dict(camel_winners),
    }


def compute_category_breakdown(
    aligned: List[Dict[str, Any]], mode: str
) -> Dict[str, Any]:
    """Compute per-category metrics."""
    if mode != "single":
        return {}

    categories = defaultdict(lambda: {"fc_scores": [], "camel_scores": []})

    for a in aligned:
        cat = a.get("category", "unknown")
        categories[cat]["fc_scores"].append(a["fastchat_score"])
        categories[cat]["camel_scores"].append(a["camel_score"])

    category_metrics = {}
    for cat, data in categories.items():
        fc_scores = data["fc_scores"]
        camel_scores = data["camel_scores"]

        if len(fc_scores) > 0:
            category_metrics[cat] = {
                "count": len(fc_scores),
                "fastchat_mean": float(np.mean(fc_scores)),
                "camel_mean": float(np.mean(camel_scores)),
                "score_diff": float(
                    np.mean([abs(f - c) for f, c in zip(fc_scores, camel_scores)])
                ),
                "correlation": float(np.corrcoef(fc_scores, camel_scores)[0, 1])
                if len(fc_scores) > 1
                else 0.0,
            }

    return category_metrics


def print_comparison_report(
    metrics: Dict[str, Any],
    category_metrics: Dict[str, Any],
    mode: str,
    fastchat_judge: str = "FastChat",
    camel_judge: str = "CAMEL",
):
    """Print formatted comparison report."""
    print("\n" + "=" * 80)
    print("CAMEL Judge vs FastChat Judge - Comparison Report")
    print("=" * 80)
    print(f"\nFastChat Judge: {fastchat_judge}")
    print(f"CAMEL Judge:    {camel_judge}")
    print(f"Mode: {mode}")
    print(f"Total Comparisons: {metrics.get('num_comparisons', 0)}")

    if mode == "single":
        print("\n--- Agreement Metrics ---")
        print(f"Pearson Correlation:      {metrics.get('pearson_correlation', 0):.4f}")
        print(
            f"Mean Score Difference:    {metrics.get('mean_score_diff', 0):.4f} ± {metrics.get('std_score_diff', 0):.4f}"
        )
        print(f"Exact Agreement Rate:     {metrics.get('exact_agreement_rate', 0):.2%}")
        print(f"Close Agreement (±1):     {metrics.get('close_agreement_rate', 0):.2%}")

        print("\n--- Score Statistics ---")
        print(
            f"FastChat - Mean: {metrics.get('fastchat_score_mean', 0):.2f}, Std: {metrics.get('fastchat_score_std', 0):.2f}"
        )
        print(
            f"CAMEL    - Mean: {metrics.get('camel_score_mean', 0):.2f}, Std: {metrics.get('camel_score_std', 0):.2f}"
        )

        if category_metrics:
            print("\n--- Category Breakdown ---")
            print(
                f"{'Category':<20} {'Count':>8} {'FastChat':>10} {'CAMEL':>10} {'Diff':>10} {'Corr':>10}"
            )
            print("-" * 80)
            for cat in sorted(category_metrics.keys()):
                m = category_metrics[cat]
                print(
                    f"{cat:<20} {m['count']:>8} {m['fastchat_mean']:>10.2f} {m['camel_mean']:>10.2f} {m['score_diff']:>10.2f} {m['correlation']:>10.4f}"
                )

    elif mode in ["pairwise-baseline", "pairwise-all"]:
        print("\n--- Agreement Metrics ---")
        print(f"Agreement Rate: {metrics.get('agreement_rate', 0):.2%}")

        print("\n--- Winner Distribution ---")
        fc_dist = metrics.get("fastchat_winner_distribution", {})
        camel_dist = metrics.get("camel_winner_distribution", {})

        print(f"\nFastChat: {fc_dist}")
        print(f"CAMEL:    {camel_dist}")

    print("\n" + "=" * 80)


def save_comparison_results(
    aligned: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    category_metrics: Dict[str, Any],
    output_file: Path,
):
    """Save comparison results to JSON."""
    results = {
        "summary_metrics": metrics,
        "category_metrics": category_metrics,
        "aligned_comparisons": aligned,
    }

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDetailed results saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Compare CAMEL vs FastChat judge")
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="Benchmark name",
    )
    parser.add_argument(
        "--fastchat-judge-model",
        type=str,
        default="ollama/gpt-oss:20b",
        help="FastChat judge model (e.g., gpt-4)",
    )
    parser.add_argument(
        "--camel-judge-model",
        type=str,
        default="gpt-oss:20b",
        help="CAMEL judge model (defaults to same as FastChat)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="single",
        choices=["single", "pairwise-baseline", "pairwise-all"],
        help="Evaluation mode",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/mt_bench/comparison_results",
        help="Output directory",
    )

    args = parser.parse_args()

    # Default CAMEL judge model to same as FastChat if not specified
    if args.camel_judge_model is None:
        args.camel_judge_model = args.fastchat_judge_model

    # Setup paths
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / "data" / args.bench_name
    question_file = data_dir / "question.jsonl"
    judgment_dir = data_dir / "model_judgment"
    output_dir = base_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Normalize judge model names (replace / and : with -)
    fc_judge_normalized = args.fastchat_judge_model.replace("/", "-").replace(":", "-")
    camel_judge_normalized = args.camel_judge_model.replace("/", "-").replace(":", "-")

    # Determine judgment files
    if args.mode == "single":
        fc_file = judgment_dir / f"{args.fastchat_judge_model}_single.jsonl"

        # Try multiple possible paths for CAMEL judgments (with directory structure or flat)
        camel_file_options = [
            # judgment_dir / args.camel_judge_model / f"{args.camel_judge_model.split('/')[-1]}_single_camel_full.jsonl",
            judgment_dir / f"{args.camel_judge_model}_single_camel_full.jsonl",
            judgment_dir / f"{camel_judge_normalized}_single_camel_full.jsonl",
        ]

        camel_file = None
        for option in camel_file_options:
            if option.exists():
                camel_file = option
                break

        if camel_file is None:
            camel_file = camel_file_options[0]  # Use first option for error message

        output_file = (
            output_dir
            / f"comparison_{fc_judge_normalized}_vs_{camel_judge_normalized}_single.json"
        )
    else:
        fc_file = judgment_dir / f"{args.fastchat_judge_model}_pair.jsonl"
        camel_file = judgment_dir / f"{args.camel_judge_model}_pair_camel_full.jsonl"
        output_file = (
            output_dir
            / f"comparison_{fc_judge_normalized}_vs_{camel_judge_normalized}_pair.json"
        )

    # Load questions (for categories)
    print("Loading questions...")
    questions = load_questions(question_file)
    print(f"Loaded {len(questions)} questions")

    # Load judgments
    print("\nLoading judgments...")
    print(f"  FastChat: {fc_file}")
    print(f"  CAMEL:    {camel_file}")

    fastchat_judgments = load_judgments_from_file(fc_file)
    camel_judgments = load_judgments_from_file(camel_file)

    print(f"\nLoaded {len(fastchat_judgments)} FastChat judgments")
    print(f"Loaded {len(camel_judgments)} CAMEL judgments")

    if not fastchat_judgments or not camel_judgments:
        print(
            "\nError: Missing judgment files. Please run gen_judgment_camel_full.py first."
        )
        return

    # Align judgments
    print("\nAligning judgments...")
    aligned = align_judgments(fastchat_judgments, camel_judgments, questions, args.mode)
    print(f"Aligned {len(aligned)} judgment pairs")

    if not aligned:
        print(
            "Error: No aligned judgments found. Check that models match between files."
        )
        return

    # Compute metrics
    print("\nComputing metrics...")
    if args.mode == "single":
        metrics = compute_metrics_single(aligned)
        category_metrics = compute_category_breakdown(aligned, args.mode)
    else:
        metrics = compute_metrics_pairwise(aligned)
        category_metrics = {}

    # Print report
    print_comparison_report(
        metrics,
        category_metrics,
        args.mode,
        fastchat_judge=args.fastchat_judge_model,
        camel_judge=args.camel_judge_model,
    )

    # Save results
    save_comparison_results(aligned, metrics, category_metrics, output_file)

    print("\nComparison complete!")


if __name__ == "__main__":
    main()
