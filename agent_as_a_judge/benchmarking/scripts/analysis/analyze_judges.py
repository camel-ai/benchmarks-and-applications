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

import json
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict
import numpy as np


def load_judgments(file_path: Path) -> List[Dict[str, Any]]:
    """Load judgments from a JSONL file."""
    judgments = []
    if not file_path.exists():
        print(f"Warning: File not found: {file_path}")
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


def align_all_judges(
    judge_data: Dict[str, List[Dict[str, Any]]], questions: Dict[int, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Align judgments from all judges."""
    # Use the first judge as reference
    reference_judge = list(judge_data.keys())[0]
    reference_judgments = judge_data[reference_judge]

    aligned = []
    for ref_j in reference_judgments:
        key = f"{ref_j['question_id']}_{ref_j['model']}_{ref_j['turn']}"

        record = {
            "question_id": ref_j["question_id"],
            "model": ref_j["model"],
            "turn": ref_j["turn"],
            "category": questions.get(ref_j["question_id"], {}).get(
                "category", "unknown"
            ),
        }

        # Add scores from all judges
        all_judges_have_data = True
        for judge_name, judgments in judge_data.items():
            # Find matching judgment
            matching = None
            for j in judgments:
                if f"{j['question_id']}_{j['model']}_{j['turn']}" == key:
                    matching = j
                    break

            if matching:
                record[f"{judge_name}_score"] = matching["score"]
                record[f"{judge_name}_judgment"] = matching.get("judgment", "")
                record[f"{judge_name}_satisfied"] = matching.get("satisfied", None)
            else:
                all_judges_have_data = False
                break

        if all_judges_have_data:
            aligned.append(record)

    return aligned


def print_table_1_overall_statistics(judge_data: Dict[str, List[Dict[str, Any]]]):
    """Table 1: Overall Statistics for Each Judge"""
    print("\n" + "=" * 100)
    print("TABLE 1: OVERALL JUDGE STATISTICS")
    print("=" * 100)
    print(
        f"{'Judge':<30} {'Total':>10} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'Median':>10}"
    )
    print("-" * 100)

    for judge_name, judgments in judge_data.items():
        scores = [j["score"] for j in judgments]

        print(
            f"{judge_name:<30} {len(scores):>10} {np.mean(scores):>10.2f} {np.std(scores):>10.2f} "
            f"{np.min(scores):>10.1f} {np.max(scores):>10.1f} {np.median(scores):>10.2f}"
        )

    print("=" * 100)


def print_table_2_pairwise_correlation(
    aligned: List[Dict[str, Any]], judge_names: List[str]
):
    """Table 2: Pairwise Correlation Matrix"""
    print("\n" + "=" * 100)
    print("TABLE 2: PAIRWISE PEARSON CORRELATION MATRIX")
    print("=" * 100)

    # Create correlation matrix
    n_judges = len(judge_names)
    corr_matrix = np.zeros((n_judges, n_judges))

    for i, judge1 in enumerate(judge_names):
        for j, judge2 in enumerate(judge_names):
            if i == j:
                corr_matrix[i][j] = 1.0
            else:
                scores1 = [a[f"{judge1}_score"] for a in aligned]
                scores2 = [a[f"{judge2}_score"] for a in aligned]
                corr_matrix[i][j] = np.corrcoef(scores1, scores2)[0, 1]

    # Print header
    print(f"{'':30}", end="")
    for name in judge_names:
        print(f"{name[:20]:>22}", end="")
    print()
    print("-" * 100)

    # Print rows
    for i, judge1 in enumerate(judge_names):
        print(f"{judge1[:28]:<30}", end="")
        for j in range(n_judges):
            print(f"{corr_matrix[i][j]:>22.4f}", end="")
        print()

    print("=" * 100)


def print_table_3_agreement_rates(
    aligned: List[Dict[str, Any]], judge_names: List[str]
):
    """Table 3: Agreement Rates Between Judges"""
    print("\n" + "=" * 100)
    print("TABLE 3: AGREEMENT RATES (% of scores within ±1 point)")
    print("=" * 100)

    # Print header
    print(f"{'':30}", end="")
    for name in judge_names:
        print(f"{name[:20]:>22}", end="")
    print()
    print("-" * 100)

    # Calculate agreement rates
    for i, judge1 in enumerate(judge_names):
        print(f"{judge1[:28]:<30}", end="")
        for judge2 in judge_names:
            if judge1 == judge2:
                print(f"{'100.00%':>22}", end="")
            else:
                scores1 = [a[f"{judge1}_score"] for a in aligned]
                scores2 = [a[f"{judge2}_score"] for a in aligned]

                close_match = sum(
                    1 for s1, s2 in zip(scores1, scores2) if abs(s1 - s2) <= 1
                )
                agreement_rate = close_match / len(scores1) * 100

                print(f"{agreement_rate:>21.2f}%", end="")
        print()

    print("=" * 100)


def print_table_4_category_breakdown(
    aligned: List[Dict[str, Any]], judge_names: List[str]
):
    """Table 4: Category-wise Average Scores"""
    print("\n" + "=" * 100)
    print("TABLE 4: CATEGORY-WISE AVERAGE SCORES")
    print("=" * 100)

    # Group by category
    categories = defaultdict(lambda: {name: [] for name in judge_names})

    for a in aligned:
        cat = a["category"]
        for judge_name in judge_names:
            categories[cat][judge_name].append(a[f"{judge_name}_score"])

    # Print header
    print(f"{'Category':<25} {'Count':>10}", end="")
    for name in judge_names:
        print(f"{name[:15]:>17}", end="")
    print()
    print("-" * 100)

    # Print rows
    for cat in sorted(categories.keys()):
        count = len(categories[cat][judge_names[0]])
        print(f"{cat:<25} {count:>10}", end="")

        for judge_name in judge_names:
            scores = categories[cat][judge_name]
            avg = np.mean(scores)
            print(f"{avg:>17.2f}", end="")
        print()

    print("=" * 100)


def print_table_5_score_distribution(
    judge_data: Dict[str, List[Dict[str, Any]]],
):
    """Table 5: Score Distribution (histogram)"""
    print("\n" + "=" * 100)
    print("TABLE 5: SCORE DISTRIBUTION (count of each score 1-10)")
    print("=" * 100)

    # Print header
    print(f"{'Judge':<30}", end="")
    for score in range(1, 11):
        print(f"{score:>8}", end="")
    print()
    print("-" * 100)

    # Print distribution for each judge
    for judge_name, judgments in judge_data.items():
        print(f"{judge_name[:28]:<30}", end="")

        scores = [j["score"] for j in judgments]
        for score_val in range(1, 11):
            count = sum(1 for s in scores if s == score_val)
            print(f"{count:>8}", end="")
        print()

    print("=" * 100)


def print_table_6_biggest_disagreements(
    aligned: List[Dict[str, Any]],
    judge_names: List[str],
    questions: Dict[int, Dict[str, Any]],
    top_n: int = 10,
):
    """Table 6: Biggest Disagreements"""
    print("\n" + "=" * 100)
    print(f"TABLE 6: TOP {top_n} BIGGEST DISAGREEMENTS (by score variance)")
    print("=" * 100)

    # Calculate variance for each item
    disagreements = []
    for a in aligned:
        scores = [a[f"{name}_score"] for name in judge_names]
        variance = np.var(scores)

        disagreements.append(
            {
                "question_id": a["question_id"],
                "model": a["model"],
                "turn": a["turn"],
                "category": a["category"],
                "variance": variance,
                "scores": scores,
                "record": a,
            }
        )

    # Sort by variance
    disagreements.sort(key=lambda x: x["variance"], reverse=True)

    # Print header
    print(
        f"{'Q_ID':<6} {'Model':<20} {'Turn':<6} {'Category':<15} {'Variance':>10}",
        end="",
    )
    for name in judge_names:
        print(f"{name[:12]:>14}", end="")
    print()
    print("-" * 100)

    # Print top disagreements
    for i, d in enumerate(disagreements[:top_n]):
        print(
            f"{d['question_id']:<6} {d['model'][:18]:<20} {d['turn']:<6} "
            f"{d['category'][:13]:<15} {d['variance']:>10.2f}",
            end="",
        )

        for name in judge_names:
            score = d["record"][f"{name}_score"]
            print(f"{score:>14.1f}", end="")
        print()

    print("=" * 100)


def print_table_7_camel_satisfaction_rate(
    judge_data: Dict[str, List[Dict[str, Any]]],
):
    """Table 7: CAMEL Judge Satisfaction Rates"""
    print("\n" + "=" * 100)
    print("TABLE 7: CAMEL JUDGE SATISFACTION RATES")
    print("=" * 100)

    # Only for CAMEL judges (those with 'satisfied' field)
    print(
        f"{'Judge':<30} {'Total':>10} {'Satisfied':>12} {'Unsatisfied':>12} {'Sat. Rate':>12}"
    )
    print("-" * 100)

    for judge_name, judgments in judge_data.items():
        # Check if this is a CAMEL judge
        if any("satisfied" in j for j in judgments):
            total = len(judgments)
            satisfied = sum(1 for j in judgments if j.get("satisfied", False))
            unsatisfied = total - satisfied
            rate = satisfied / total * 100 if total > 0 else 0

            print(
                f"{judge_name:<30} {total:>10} {satisfied:>12} {unsatisfied:>12} {rate:>11.2f}%"
            )

    print("=" * 100)


def print_table_8_mean_score_differences(
    aligned: List[Dict[str, Any]], judge_names: List[str]
):
    """Table 8: Mean Absolute Score Differences"""
    print("\n" + "=" * 100)
    print("TABLE 8: MEAN ABSOLUTE SCORE DIFFERENCES")
    print("=" * 100)

    # Print header
    print(f"{'':30}", end="")
    for name in judge_names:
        print(f"{name[:20]:>22}", end="")
    print()
    print("-" * 100)

    # Calculate mean differences
    for judge1 in judge_names:
        print(f"{judge1[:28]:<30}", end="")
        for judge2 in judge_names:
            if judge1 == judge2:
                print(f"{'0.00':>22}", end="")
            else:
                scores1 = [a[f"{judge1}_score"] for a in aligned]
                scores2 = [a[f"{judge2}_score"] for a in aligned]

                mean_diff = np.mean([abs(s1 - s2) for s1, s2 in zip(scores1, scores2)])
                print(f"{mean_diff:>22.2f}", end="")
        print()

    print("=" * 100)


def main():
    # Setup paths
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / "data" / "mt_bench"
    judgment_dir = data_dir / "model_judgment"
    questions_file = data_dir / "question.jsonl"

    # Define judges to compare
    judges = {
        "GPT-4 (FastChat)": judgment_dir / "gpt-4_single.jsonl",
        "Ollama gpt-oss:20b": judgment_dir / "ollama" / "gpt-oss:20b_single.jsonl",
        "CAMEL gpt-oss:20b": judgment_dir / "gpt-oss:20b_single_camel_full.jsonl",
        "CAMEL gpt-oss:120b": judgment_dir / "gpt-oss:120b_single_camel_full.jsonl",
    }

    # Load data
    print("Loading data...")
    judge_data = {}
    for name, path in judges.items():
        judgments = load_judgments(path)
        if judgments:
            judge_data[name] = judgments
            print(f"  {name}: {len(judgments)} judgments")
        else:
            print(f"  {name}: NOT FOUND")

    questions = load_questions(questions_file)
    print(f"  Questions: {len(questions)}")

    if not judge_data:
        print("\nError: No judgment files found!")
        return

    # Align judgments
    print("\nAligning judgments...")
    aligned = align_all_judges(judge_data, questions)
    print(f"  Aligned {len(aligned)} judgment sets")

    if not aligned:
        print("\nError: No aligned judgments found!")
        return

    judge_names = list(judge_data.keys())

    # Generate all tables
    print("\n" + "#" * 100)
    print("# COMPREHENSIVE JUDGE COMPARISON ANALYSIS")
    print("#" * 100)

    print_table_1_overall_statistics(judge_data)
    print_table_2_pairwise_correlation(aligned, judge_names)
    print_table_3_agreement_rates(aligned, judge_names)
    print_table_4_category_breakdown(aligned, judge_names)
    print_table_5_score_distribution(judge_data)
    print_table_6_biggest_disagreements(aligned, judge_names, questions, top_n=15)
    print_table_7_camel_satisfaction_rate(judge_data)
    print_table_8_mean_score_differences(aligned, judge_names)

    print("\n" + "#" * 100)
    print("# END OF ANALYSIS")
    print("#" * 100)


if __name__ == "__main__":
    main()
