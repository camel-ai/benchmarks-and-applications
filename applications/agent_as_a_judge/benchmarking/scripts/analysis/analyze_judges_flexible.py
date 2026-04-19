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
Flexible judge comparison that shows multiple alignment scenarios.
"""

import json
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict
import numpy as np


def load_judgments(file_path: Path) -> List[Dict[str, Any]]:
    """Load judgments from a JSONL file."""
    judgments = []
    if not file_path.exists():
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
        return questions

    with open(file_path, "r") as f:
        for line in f:
            try:
                q = json.loads(line)
                questions[q["question_id"]] = q
            except json.JSONDecodeError:
                continue

    return questions


def align_specific_judges(
    judge_data: Dict[str, List[Dict[str, Any]]],
    judge_subset: List[str],
    questions: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Align judgments from specific subset of judges."""
    # Use the first judge in subset as reference
    reference_judge = judge_subset[0]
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

        # Add scores from judges in subset
        all_judges_have_data = True
        for judge_name in judge_subset:
            # Find matching judgment
            matching = None
            for j in judge_data[judge_name]:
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


def print_comparison_table(
    aligned: List[Dict[str, Any]], judge_names: List[str], title: str
):
    """Print comparison table for specific judge subset."""
    print("\n" + "=" * 100)
    print(f"COMPARISON: {title}")
    print(f"Total Aligned Judgments: {len(aligned)}")
    print("=" * 100)

    # Overall statistics
    print("\n--- Overall Statistics ---")
    print(
        f"{'Judge':<30} {'Count':>10} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}"
    )
    print("-" * 100)

    for name in judge_names:
        scores = [a[f"{name}_score"] for a in aligned]
        print(
            f"{name:<30} {len(scores):>10} {np.mean(scores):>10.2f} {np.std(scores):>10.2f} "
            f"{np.min(scores):>10.1f} {np.max(scores):>10.1f}"
        )

    # Pairwise correlations
    if len(judge_names) >= 2:
        print("\n--- Pairwise Correlations ---")
        for i in range(len(judge_names)):
            for j in range(i + 1, len(judge_names)):
                scores1 = [a[f"{judge_names[i]}_score"] for a in aligned]
                scores2 = [a[f"{judge_names[j]}_score"] for a in aligned]
                corr = np.corrcoef(scores1, scores2)[0, 1]

                # Mean absolute difference
                mean_diff = np.mean([abs(s1 - s2) for s1, s2 in zip(scores1, scores2)])

                # Agreement rate
                close_match = sum(
                    1 for s1, s2 in zip(scores1, scores2) if abs(s1 - s2) <= 1
                )
                agreement = close_match / len(scores1) * 100

                print(f"{judge_names[i]} ↔ {judge_names[j]}:")
                print(
                    f"  Correlation: {corr:.4f} | Mean Diff: {mean_diff:.2f} | Agreement (±1): {agreement:.1f}%"
                )

    # Category breakdown
    print("\n--- Category Breakdown ---")
    categories = defaultdict(lambda: {name: [] for name in judge_names})

    for a in aligned:
        cat = a["category"]
        for name in judge_names:
            categories[cat][name].append(a[f"{name}_score"])

    print(f"{'Category':<20} {'Count':>8}", end="")
    for name in judge_names:
        print(f"{name[:15]:>17}", end="")
    print()
    print("-" * 100)

    for cat in sorted(categories.keys()):
        count = len(categories[cat][judge_names[0]])
        print(f"{cat:<20} {count:>8}", end="")

        for name in judge_names:
            scores = categories[cat][name]
            avg = np.mean(scores)
            print(f"{avg:>17.2f}", end="")
        print()

    # CAMEL satisfaction rates (if applicable)
    camel_judges = [n for n in judge_names if "CAMEL" in n]
    if camel_judges:
        print("\n--- CAMEL Satisfaction Rates ---")
        print(f"{'Judge':<30} {'Satisfied':>12} {'Unsatisfied':>12} {'Rate':>12}")
        print("-" * 100)

        for name in camel_judges:
            satisfied = sum(1 for a in aligned if a.get(f"{name}_satisfied", False))
            unsatisfied = len(aligned) - satisfied
            rate = satisfied / len(aligned) * 100
            print(f"{name:<30} {satisfied:>12} {unsatisfied:>12} {rate:>11.2f}%")

    print("=" * 100)


def main():
    # Setup paths
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / "data" / "mt_bench"
    judgment_dir = data_dir / "model_judgment"
    questions_file = data_dir / "question.jsonl"

    # Define judges
    judges = {
        "GPT-4": judgment_dir / "gpt-4_single.jsonl",
        "Ollama": judgment_dir / "ollama" / "gpt-oss:20b_single.jsonl",
        "CAMEL-20b": judgment_dir / "gpt-oss:20b_single_camel_full_sat.jsonl",
        "CAMEL-120b": judgment_dir / "gpt-oss:120b_single_camel_full.jsonl",
    }

    # Load data
    print("Loading data...")
    judge_data = {}
    for name, path in judges.items():
        judgments = load_judgments(path)
        if judgments:
            judge_data[name] = judgments
            print(f"  {name}: {len(judgments)} judgments")

    questions = load_questions(questions_file)
    print(f"  Questions: {len(questions)}")

    print("\n" + "#" * 100)
    print("# FLEXIBLE JUDGE COMPARISON ANALYSIS")
    print("#" * 100)

    # Scenario 1: All 4 judges (most restrictive)
    aligned_all = align_specific_judges(
        judge_data, ["GPT-4", "Ollama", "CAMEL-20b", "CAMEL-120b"], questions
    )
    print_comparison_table(
        aligned_all, ["GPT-4", "Ollama", "CAMEL-20b", "CAMEL-120b"], "All 4 Judges"
    )

    # Scenario 2: GPT-4 vs CAMEL-20b vs Ollama (no 120b)
    aligned_3judges = align_specific_judges(
        judge_data, ["GPT-4", "Ollama", "CAMEL-20b"], questions
    )
    print_comparison_table(
        aligned_3judges,
        ["GPT-4", "Ollama", "CAMEL-20b"],
        "GPT-4 vs Ollama vs CAMEL-20b (Most Data)",
    )

    # Scenario 3: GPT-4 vs CAMEL-20b vs CAMEL-120b (maximum coverage)
    aligned_gpt4_camel20 = align_specific_judges(
        judge_data, ["GPT-4", "CAMEL-20b", "CAMEL-120b"], questions
    )
    print_comparison_table(
        aligned_gpt4_camel20,
        ["GPT-4", "CAMEL-20b", "CAMEL-120b"],
        "GPT-4 vs CAMEL-20b vs CAMEL-120b (Full Coverage)",
    )

    # Scenario 4: GPT-4 vs CAMEL-120b
    aligned_gpt4_camel120 = align_specific_judges(
        judge_data, ["GPT-4", "CAMEL-120b"], questions
    )
    print_comparison_table(
        aligned_gpt4_camel120, ["GPT-4", "CAMEL-120b"], "GPT-4 vs CAMEL-120b"
    )

    # Scenario 5: CAMEL-20b vs CAMEL-120b
    aligned_camel_both = align_specific_judges(
        judge_data, ["CAMEL-20b", "CAMEL-120b"], questions
    )
    print_comparison_table(
        aligned_camel_both, ["CAMEL-20b", "CAMEL-120b"], "CAMEL-20b vs CAMEL-120b"
    )

    # Scenario 6: Ollama vs CAMEL-20b
    aligned_ollama_camel = align_specific_judges(
        judge_data, ["Ollama", "CAMEL-20b"], questions
    )
    print_comparison_table(
        aligned_ollama_camel, ["Ollama", "CAMEL-20b"], "Ollama vs CAMEL-20b"
    )

    print("\n" + "#" * 100)
    print("# END OF FLEXIBLE ANALYSIS")
    print("#" * 100)


if __name__ == "__main__":
    main()
