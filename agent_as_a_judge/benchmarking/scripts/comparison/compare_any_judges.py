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
Simple comparison script for any two judgment files.

This script can compare ANY two judgment files regardless of:
- Judge model used
- How they were generated (FastChat, CAMEL, Ollama, etc.)
- File naming conventions

Usage:
    python compare_any_judges.py \
        --judge1 data/mt_bench/model_judgment/gpt-4_single.jsonl \
        --judge2 data/mt_bench/model_judgment/ollama-gpt-oss-20b_single.jsonl \
        --questions data/mt_bench/question.jsonl
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List
from collections import defaultdict
import numpy as np


def load_judgments(file_path: Path) -> List[Dict[str, Any]]:
    """Load judgments from a JSONL file."""
    judgments = []
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        return judgments

    with open(file_path, "r") as f:
        for line in f:
            try:
                judgments.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return judgments


def load_questions(file_path: Path) -> Dict[int, Dict[str, Any]]:
    """Load questions and index by question_id."""
    questions = {}
    if not file_path.exists():
        print(f"Warning: Questions file not found: {file_path}")
        return questions

    with open(file_path, "r") as f:
        for line in f:
            try:
                q = json.loads(line)
                questions[q["question_id"]] = q
            except json.JSONDecodeError:
                continue

    return questions


def align_judgments_simple(
    judge1_list: List[Dict[str, Any]],
    judge2_list: List[Dict[str, Any]],
    questions: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Align judgments by (question_id, model, turn)."""
    # Index judge2 by key
    judge2_index = {}
    for j in judge2_list:
        key = f"{j['question_id']}_{j['model']}_{j['turn']}"
        judge2_index[key] = j

    # Match judge1 with judge2
    aligned = []
    for j1 in judge1_list:
        key = f"{j1['question_id']}_{j1['model']}_{j1['turn']}"

        if key in judge2_index:
            j2 = judge2_index[key]

            # Get category from questions
            q_id = j1["question_id"]
            category = questions[q_id]["category"] if q_id in questions else "unknown"

            aligned.append(
                {
                    "question_id": j1["question_id"],
                    "model": j1["model"],
                    "turn": j1["turn"],
                    "category": category,
                    "judge1_score": j1["score"],
                    "judge2_score": j2["score"],
                    "judge1_judgment": j1.get("judgment", ""),
                    "judge2_judgment": j2.get("judgment", ""),
                }
            )

    return aligned


def compute_comparison_metrics(aligned: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute comparison metrics."""
    if not aligned:
        return {}

    judge1_scores = [a["judge1_score"] for a in aligned]
    judge2_scores = [a["judge2_score"] for a in aligned]

    # Correlation
    correlation = float(np.corrcoef(judge1_scores, judge2_scores)[0, 1])

    # Differences
    diffs = [abs(a["judge1_score"] - a["judge2_score"]) for a in aligned]
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs))

    # Agreement
    exact_match = sum(1 for a in aligned if a["judge1_score"] == a["judge2_score"])
    close_match = sum(
        1 for a in aligned if abs(a["judge1_score"] - a["judge2_score"]) <= 1
    )

    exact_agreement = exact_match / len(aligned)
    close_agreement = close_match / len(aligned)

    # Score stats
    judge1_mean = float(np.mean(judge1_scores))
    judge1_std = float(np.std(judge1_scores))
    judge2_mean = float(np.mean(judge2_scores))
    judge2_std = float(np.std(judge2_scores))

    return {
        "num_comparisons": len(aligned),
        "pearson_correlation": correlation,
        "mean_score_diff": mean_diff,
        "std_score_diff": std_diff,
        "exact_agreement_rate": exact_agreement,
        "close_agreement_rate": close_agreement,
        "judge1_score_mean": judge1_mean,
        "judge1_score_std": judge1_std,
        "judge2_score_mean": judge2_mean,
        "judge2_score_std": judge2_std,
    }


def compute_category_metrics(aligned: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute per-category metrics."""
    categories = defaultdict(lambda: {"j1_scores": [], "j2_scores": []})

    for a in aligned:
        cat = a.get("category", "unknown")
        categories[cat]["j1_scores"].append(a["judge1_score"])
        categories[cat]["j2_scores"].append(a["judge2_score"])

    category_metrics = {}
    for cat, data in categories.items():
        j1_scores = data["j1_scores"]
        j2_scores = data["j2_scores"]

        if len(j1_scores) > 1:
            category_metrics[cat] = {
                "count": len(j1_scores),
                "judge1_mean": float(np.mean(j1_scores)),
                "judge2_mean": float(np.mean(j2_scores)),
                "score_diff": float(
                    np.mean([abs(s1 - s2) for s1, s2 in zip(j1_scores, j2_scores)])
                ),
                "correlation": float(np.corrcoef(j1_scores, j2_scores)[0, 1]),
            }

    return category_metrics


def print_comparison_report(
    metrics: Dict[str, Any],
    category_metrics: Dict[str, Any],
    judge1_name: str,
    judge2_name: str,
):
    """Print formatted comparison report."""
    print("\n" + "=" * 80)
    print("Judge Comparison Report")
    print("=" * 80)
    print(f"\nJudge 1: {judge1_name}")
    print(f"Judge 2: {judge2_name}")
    print(f"Total Comparisons: {metrics.get('num_comparisons', 0)}")

    print("\n--- Agreement Metrics ---")
    print(f"Pearson Correlation:      {metrics.get('pearson_correlation', 0):.4f}")
    print(
        f"Mean Score Difference:    {metrics.get('mean_score_diff', 0):.4f} ± {metrics.get('std_score_diff', 0):.4f}"
    )
    print(f"Exact Agreement Rate:     {metrics.get('exact_agreement_rate', 0):.2%}")
    print(f"Close Agreement (±1):     {metrics.get('close_agreement_rate', 0):.2%}")

    print("\n--- Score Statistics ---")
    print(
        f"Judge 1 - Mean: {metrics.get('judge1_score_mean', 0):.2f}, Std: {metrics.get('judge1_score_std', 0):.2f}"
    )
    print(
        f"Judge 2 - Mean: {metrics.get('judge2_score_mean', 0):.2f}, Std: {metrics.get('judge2_score_std', 0):.2f}"
    )

    if category_metrics:
        print("\n--- Category Breakdown ---")
        print(
            f"{'Category':<20} {'Count':>8} {'Judge1':>10} {'Judge2':>10} {'Diff':>10} {'Corr':>10}"
        )
        print("-" * 80)
        for cat in sorted(category_metrics.keys()):
            m = category_metrics[cat]
            print(
                f"{cat:<20} {m['count']:>8} {m['judge1_mean']:>10.2f} {m['judge2_mean']:>10.2f} {m['score_diff']:>10.2f} {m['correlation']:>10.4f}"
            )

    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Compare any two judgment files")
    parser.add_argument(
        "--judge1",
        type=str,
        required=True,
        help="First judgment file path",
    )
    parser.add_argument(
        "--judge2",
        type=str,
        required=True,
        help="Second judgment file path",
    )
    parser.add_argument(
        "--questions",
        type=str,
        default="data/mt_bench/question.jsonl",
        help="Questions file (for category info)",
    )
    parser.add_argument(
        "--judge1-name",
        type=str,
        default=None,
        help="Name for judge 1 (defaults to filename)",
    )
    parser.add_argument(
        "--judge2-name",
        type=str,
        default=None,
        help="Name for judge 2 (defaults to filename)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for detailed results",
    )

    args = parser.parse_args()

    # Setup paths
    judge1_file = Path(args.judge1)
    judge2_file = Path(args.judge2)
    questions_file = Path(args.questions)

    # Get names
    judge1_name = args.judge1_name or judge1_file.stem
    judge2_name = args.judge2_name or judge2_file.stem

    # Load data
    print(f"Loading Judge 1: {judge1_file}")
    judge1_judgments = load_judgments(judge1_file)
    print(f"  Loaded {len(judge1_judgments)} judgments")

    print(f"\nLoading Judge 2: {judge2_file}")
    judge2_judgments = load_judgments(judge2_file)
    print(f"  Loaded {len(judge2_judgments)} judgments")

    print(f"\nLoading questions: {questions_file}")
    questions = load_questions(questions_file)
    print(f"  Loaded {len(questions)} questions")

    if not judge1_judgments or not judge2_judgments:
        print("\nError: One or both judgment files are empty or missing.")
        return

    # Align and compare
    print("\nAligning judgments...")
    aligned = align_judgments_simple(judge1_judgments, judge2_judgments, questions)
    print(f"Aligned {len(aligned)} judgment pairs")

    if not aligned:
        print("Error: No matching judgments found between the two files.")
        print("Check that both files judge the same models and questions.")
        return

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_comparison_metrics(aligned)
    category_metrics = compute_category_metrics(aligned)

    # Print report
    print_comparison_report(metrics, category_metrics, judge1_name, judge2_name)

    # Save detailed results if requested
    if args.output:
        output_file = Path(args.output)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        results = {
            "judge1_name": judge1_name,
            "judge2_name": judge2_name,
            "summary_metrics": metrics,
            "category_metrics": category_metrics,
            "aligned_comparisons": aligned,
        }

        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\nDetailed results saved to: {output_file}")


if __name__ == "__main__":
    main()
