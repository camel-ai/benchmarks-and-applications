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
from typing import Dict, List, Any, Tuple
from collections import defaultdict

try:
    from datasets import load_dataset
except ImportError:
    print("Please install datasets: pip install datasets")
    exit(1)

try:
    from sklearn.metrics import cohen_kappa_score, confusion_matrix  # noqa: F401
except ImportError:
    print("Please install sklearn: pip install scikit-learn")
    exit(1)


def load_llm_pairwise_judgments(file_path: Path) -> Dict[Tuple, Dict]:
    """
    Load LLM pairwise judgments and index by (question_id, model_a, model_b, turn).

    The local format uses g1_winner/g2_winner for position-swapped evaluations.
    We take the consistent winner or use g1_winner if they disagree.
    """
    judgments = {}

    if not file_path.exists():
        print(f"Warning: File not found: {file_path}")
        return judgments

    with open(file_path, "r") as f:
        for line in f:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            question_id = data["question_id"]
            model_1 = data["model_1"]
            model_2 = data["model_2"]
            turn = data["turn"]

            # Determine winner from g1 and g2 evaluations
            g1_winner = data.get("g1_winner", "error")
            g2_winner = data.get("g2_winner", "error")

            # Convert to consistent format (model_a/model_b)
            # g1: model_1 is presented first
            # g2: model_2 is presented first (swapped), so winner labels are inverted

            # Normalize g2_winner to g1 perspective
            if g2_winner == "model_1":
                g2_winner_normalized = "model_2"
            elif g2_winner == "model_2":
                g2_winner_normalized = "model_1"
            else:
                g2_winner_normalized = g2_winner  # tie or error

            # Determine final winner
            if g1_winner == g2_winner_normalized:
                final_winner = g1_winner
            elif g1_winner in ["error", "tie"] and g2_winner_normalized not in [
                "error",
                "tie",
            ]:
                final_winner = g2_winner_normalized
            elif g2_winner_normalized in ["error", "tie"] and g1_winner not in [
                "error",
                "tie",
            ]:
                final_winner = g1_winner
            else:
                # Disagreement - use g1 as default
                final_winner = g1_winner

            # Map model_1/model_2 to model_a/model_b
            winner_mapped = final_winner.replace("model_1", "model_a").replace(
                "model_2", "model_b"
            )

            # Store both orderings for matching
            key1 = (question_id, model_1, model_2, turn)
            key2 = (question_id, model_2, model_1, turn)

            judgments[key1] = {
                "winner": winner_mapped,
                "model_a": model_1,
                "model_b": model_2,
                "g1_winner": g1_winner,
                "g2_winner": g2_winner,
                "judgment": data.get("g1_judgment", ""),
            }

            # For reversed key, swap the winner
            winner_reversed = winner_mapped
            if winner_mapped == "model_a":
                winner_reversed = "model_b"
            elif winner_mapped == "model_b":
                winner_reversed = "model_a"

            judgments[key2] = {
                "winner": winner_reversed,
                "model_a": model_2,
                "model_b": model_1,
                "g1_winner": g1_winner,
                "g2_winner": g2_winner,
                "judgment": data.get("g1_judgment", ""),
            }

    return judgments


def load_human_judgments():
    """Load human judgments from HuggingFace dataset."""
    print("Loading MT-Bench human judgments from HuggingFace...")
    ds = load_dataset("lmsys/mt_bench_human_judgments")
    return ds["human"]


def load_questions(file_path: Path) -> Dict[int, Dict]:
    """Load questions to get categories."""
    questions = {}
    if file_path.exists():
        with open(file_path, "r") as f:
            for line in f:
                try:
                    q = json.loads(line)
                    questions[q["question_id"]] = q
                except json.JSONDecodeError:
                    continue
    return questions


def align_judgments(
    human_judgments, llm_judgments: Dict[Tuple, Dict], questions: Dict[int, Dict]
) -> List[Dict]:
    """Align human and LLM judgments by matching keys."""
    aligned = []
    not_found = 0

    for human in human_judgments:
        question_id = human["question_id"]
        model_a = human["model_a"]
        model_b = human["model_b"]
        turn = human["turn"]
        human_winner = human["winner"]

        key = (question_id, model_a, model_b, turn)

        if key in llm_judgments:
            llm = llm_judgments[key]
            category = questions.get(question_id, {}).get("category", "unknown")

            aligned.append(
                {
                    "question_id": question_id,
                    "model_a": model_a,
                    "model_b": model_b,
                    "turn": turn,
                    "category": category,
                    "human_winner": human_winner,
                    "llm_winner": llm["winner"],
                    "human_judge": human["judge"],
                }
            )
        else:
            not_found += 1

    print(f"  Matched: {len(aligned)}, Not found: {not_found}")
    return aligned


def compute_metrics(aligned: List[Dict]) -> Dict[str, Any]:
    """Compute evaluation metrics."""
    if not aligned:
        return {}

    human_winners = [a["human_winner"] for a in aligned]
    llm_winners = [a["llm_winner"] for a in aligned]

    # Exact agreement
    exact_match = sum(1 for h, w in zip(human_winners, llm_winners) if h == w)
    agreement_rate = exact_match / len(aligned) * 100

    # Agreement excluding ties
    non_tie_pairs = [
        (h, w) for h, w in zip(human_winners, llm_winners) if h != "tie" and w != "tie"
    ]
    if non_tie_pairs:
        non_tie_match = sum(1 for h, w in non_tie_pairs if h == w)
        agreement_no_ties = non_tie_match / len(non_tie_pairs) * 100
    else:
        agreement_no_ties = 0

    # Cohen's Kappa
    try:
        kappa = cohen_kappa_score(human_winners, llm_winners)
    except Exception:
        kappa = float("nan")

    # Win rate comparison
    human_a_wins = sum(1 for h in human_winners if h == "model_a") / len(aligned) * 100
    human_b_wins = sum(1 for h in human_winners if h == "model_b") / len(aligned) * 100
    human_ties = sum(1 for h in human_winners if h == "tie") / len(aligned) * 100

    llm_a_wins = sum(1 for w in llm_winners if w == "model_a") / len(aligned) * 100
    llm_b_wins = sum(1 for w in llm_winners if w == "model_b") / len(aligned) * 100
    llm_ties = sum(1 for w in llm_winners if w == "tie") / len(aligned) * 100

    return {
        "total": len(aligned),
        "exact_match": exact_match,
        "agreement_rate": agreement_rate,
        "agreement_no_ties": agreement_no_ties,
        "non_tie_count": len(non_tie_pairs),
        "kappa": kappa,
        "human_a_wins": human_a_wins,
        "human_b_wins": human_b_wins,
        "human_ties": human_ties,
        "llm_a_wins": llm_a_wins,
        "llm_b_wins": llm_b_wins,
        "llm_ties": llm_ties,
    }


def print_results(metrics: Dict[str, Any], name: str):
    """Print evaluation results."""
    print("\n" + "=" * 80)
    print(f"EVALUATION RESULTS: {name} vs Human Judgments")
    print("=" * 80)

    print(f"\n{'Metric':<40} {'Value':>15}")
    print("-" * 55)
    print(f"{'Total matched pairs':<40} {metrics['total']:>15}")
    print(f"{'Exact agreement':<40} {metrics['exact_match']:>15}")
    print(f"{'Agreement rate':<40} {metrics['agreement_rate']:>14.2f}%")
    print(f"{'Agreement (excluding ties)':<40} {metrics['agreement_no_ties']:>14.2f}%")
    print(f"{'Non-tie pairs':<40} {metrics['non_tie_count']:>15}")
    print(f"{'Cohens Kappa':<40} {metrics['kappa']:>15.4f}")

    print("\n" + "-" * 55)
    print("Winner Distribution Comparison:")
    print("-" * 55)
    print(f"{'':20} {'Human':>15} {'LLM':>15}")
    print(
        f"{'Model A wins':<20} {metrics['human_a_wins']:>14.1f}% {metrics['llm_a_wins']:>14.1f}%"
    )
    print(
        f"{'Model B wins':<20} {metrics['human_b_wins']:>14.1f}% {metrics['llm_b_wins']:>14.1f}%"
    )
    print(f"{'Ties':<20} {metrics['human_ties']:>14.1f}% {metrics['llm_ties']:>14.1f}%")
    print("=" * 80)


def print_confusion_matrix(aligned: List[Dict]):
    """Print confusion matrix."""
    if not aligned:
        return

    human_winners = [a["human_winner"] for a in aligned]
    llm_winners = [a["llm_winner"] for a in aligned]

    labels = ["model_a", "model_b", "tie"]

    # Build confusion matrix manually for better control
    cm = defaultdict(lambda: defaultdict(int))
    for h, w in zip(human_winners, llm_winners):
        cm[h][w] += 1

    print("\n" + "=" * 80)
    print("CONFUSION MATRIX (Human \\ LLM)")
    print("=" * 80)

    # Header
    print(f"{'Human LLM':<15}", end="")
    for label in labels:
        print(f"{label:>15}", end="")
    print(f"{'Total':>15}")
    print("-" * 75)

    # Rows
    for h_label in labels:
        print(f"{h_label:<15}", end="")
        row_total = 0
        for l_label in labels:
            count = cm[h_label][l_label]
            row_total += count
            print(f"{count:>15}", end="")
        print(f"{row_total:>15}")

    # Column totals
    print("-" * 75)
    print(f"{'Total':<15}", end="")
    grand_total = 0
    for l_label in labels:
        col_total = sum(cm[h][l_label] for h in labels)
        grand_total += col_total
        print(f"{col_total:>15}", end="")
    print(f"{grand_total:>15}")
    print("=" * 80)


def print_category_breakdown(aligned: List[Dict]):
    """Print agreement by category."""
    if not aligned:
        return

    categories = defaultdict(list)
    for a in aligned:
        categories[a["category"]].append(a)

    print("\n" + "=" * 80)
    print("AGREEMENT BY CATEGORY")
    print("=" * 80)
    print(f"{'Category':<20} {'Count':>10} {'Agreement':>15} {'Kappa':>12}")
    print("-" * 60)

    for cat in sorted(categories.keys()):
        items = categories[cat]
        metrics = compute_metrics(items)
        print(
            f"{cat:<20} {len(items):>10} {metrics['agreement_rate']:>14.1f}% {metrics['kappa']:>12.3f}"
        )

    print("=" * 80)


def print_disagreement_examples(aligned: List[Dict], n: int = 10):
    """Print examples where human and LLM disagree."""
    disagreements = [a for a in aligned if a["human_winner"] != a["llm_winner"]]

    if not disagreements:
        print("\nNo disagreements found!")
        return

    print("\n" + "=" * 80)
    print(
        f"SAMPLE DISAGREEMENTS (showing {min(n, len(disagreements))} of {len(disagreements)})"
    )
    print("=" * 80)

    for i, d in enumerate(disagreements[:n]):
        print(
            f"\n{i+1}. Question {d['question_id']} (Turn {d['turn']}) - {d['category']}"
        )
        print(f"   Models: {d['model_a']} vs {d['model_b']}")
        print(f"   Human: {d['human_winner']} | LLM: {d['llm_winner']}")

    print("=" * 80)


def main():
    # Setup paths
    base_dir = Path(__file__).parent.parent.parent
    data_dir = base_dir / "data" / "mt_bench"
    judgment_dir = data_dir / "model_judgment"
    questions_file = data_dir / "question.jsonl"

    # Load questions for categories
    questions = load_questions(questions_file)
    print(f"Loaded {len(questions)} questions")

    # Load human judgments
    human_judgments = load_human_judgments()
    print(f"Loaded {len(human_judgments)} human judgments")

    # Define LLM judges to evaluate
    llm_judges = {
        "GPT-4 (FastChat)": judgment_dir / "gpt-4_pair.jsonl",
        "CAMEL gpt-oss:120b": judgment_dir
        / "openai"
        / "gpt-oss:120b_pair_camel_full.jsonl",
    }

    all_metrics = {}

    # Evaluate each LLM judge against human
    for judge_name, judge_path in llm_judges.items():
        print(f"\n{'#'*80}")
        print(f"# Evaluating: {judge_name}")
        print(f"{'#'*80}")

        # Load LLM judgments
        print(f"Loading {judge_path}...")
        llm_judgments = load_llm_pairwise_judgments(judge_path)
        print(f"  Loaded {len(llm_judgments) // 2} unique pairwise judgments")

        # Align with human judgments
        print("Aligning judgments...")
        aligned = align_judgments(human_judgments, llm_judgments, questions)

        if not aligned:
            print("No aligned judgments found!")
            continue

        # Compute and print metrics
        metrics = compute_metrics(aligned)
        all_metrics[judge_name] = metrics
        print_results(metrics, judge_name)
        print_confusion_matrix(aligned)
        print_category_breakdown(aligned)
        print_disagreement_examples(aligned, n=10)

    # Print head-to-head comparison table
    if len(all_metrics) > 1:
        print_comparison_table(all_metrics)

    # Compare the two LLM judges against each other
    judge_names = list(llm_judges.keys())
    if len(judge_names) >= 2:
        print(f"\n{'#'*80}")
        print(f"# Head-to-Head: {judge_names[0]} vs {judge_names[1]}")
        print(f"{'#'*80}")

        j1 = load_llm_pairwise_judgments(llm_judges[judge_names[0]])
        j2 = load_llm_pairwise_judgments(llm_judges[judge_names[1]])

        # Align the two judges with each other
        aligned_j2j = align_two_judges(j1, j2, questions)
        if aligned_j2j:
            j2j_metrics = compute_metrics_j2j(aligned_j2j)
            print_results_j2j(j2j_metrics, judge_names[0], judge_names[1])

    print("\n" + "#" * 80)
    print("# EVALUATION COMPLETE")
    print("#" * 80)


def align_two_judges(
    judge_1: Dict[Tuple, Dict],
    judge_2: Dict[Tuple, Dict],
    questions: Dict[int, Dict],
) -> List[Dict]:
    """Align two LLM judges by matching keys."""
    aligned = []

    for key, j1 in judge_1.items():
        if key in judge_2:
            q_id = key[0]
            category = questions.get(q_id, {}).get("category", "unknown")
            aligned.append(
                {
                    "question_id": q_id,
                    "model_a": key[1],
                    "model_b": key[2],
                    "turn": key[3],
                    "category": category,
                    "judge_1_winner": j1["winner"],
                    "judge_2_winner": judge_2[key]["winner"],
                }
            )

    # Deduplicate (we stored both orderings)
    seen = set()
    deduped = []
    for a in aligned:
        k = (a["question_id"], tuple(sorted([a["model_a"], a["model_b"]])), a["turn"])
        if k not in seen:
            seen.add(k)
            deduped.append(a)

    print(f"  Aligned {len(deduped)} common pairwise judgments")
    return deduped


def compute_metrics_j2j(aligned: List[Dict]) -> Dict[str, Any]:
    """Compute agreement metrics between two judges."""
    if not aligned:
        return {}

    j1_winners = [a["judge_1_winner"] for a in aligned]
    j2_winners = [a["judge_2_winner"] for a in aligned]

    exact_match = sum(1 for a, b in zip(j1_winners, j2_winners) if a == b)
    agreement_rate = exact_match / len(aligned) * 100

    non_tie_pairs = [
        (a, b) for a, b in zip(j1_winners, j2_winners) if a != "tie" and b != "tie"
    ]
    if non_tie_pairs:
        non_tie_match = sum(1 for a, b in non_tie_pairs if a == b)
        agreement_no_ties = non_tie_match / len(non_tie_pairs) * 100
    else:
        agreement_no_ties = 0

    try:
        kappa = cohen_kappa_score(j1_winners, j2_winners)
    except Exception:
        kappa = float("nan")

    return {
        "total": len(aligned),
        "exact_match": exact_match,
        "agreement_rate": agreement_rate,
        "agreement_no_ties": agreement_no_ties,
        "non_tie_count": len(non_tie_pairs),
        "kappa": kappa,
    }


def print_results_j2j(metrics: Dict[str, Any], name_1: str, name_2: str):
    """Print judge-to-judge comparison results."""
    print(f"\n{'Metric':<40} {'Value':>15}")
    print("-" * 55)
    print(f"{'Total common judgments':<40} {metrics['total']:>15}")
    print(f"{'Exact agreement':<40} {metrics['exact_match']:>15}")
    print(f"{'Agreement rate':<40} {metrics['agreement_rate']:>14.2f}%")
    print(f"{'Agreement (excluding ties)':<40} {metrics['agreement_no_ties']:>14.2f}%")
    print(f"{'Non-tie pairs':<40} {metrics['non_tie_count']:>15}")
    print(f"{'Cohens Kappa':<40} {metrics['kappa']:>15.4f}")
    print("=" * 55)


def print_comparison_table(all_metrics: Dict[str, Dict]):
    """Print side-by-side comparison of all judges vs human."""
    print("\n" + "=" * 90)
    print("SUMMARY: ALL JUDGES vs HUMAN JUDGMENTS")
    print("=" * 90)

    judge_names = list(all_metrics.keys())
    header = f"{'Metric':<30}"
    for name in judge_names:
        header += f"{name[:25]:>30}"
    print(header)
    print("-" * 90)

    rows = [
        ("Total matched", "total", "d"),
        ("Agreement rate", "agreement_rate", ".2f"),
        ("Agreement (no ties)", "agreement_no_ties", ".2f"),
        ("Cohens Kappa", "kappa", ".4f"),
        ("Human Model A wins %", "human_a_wins", ".1f"),
        ("Human Model B wins %", "human_b_wins", ".1f"),
        ("Human Ties %", "human_ties", ".1f"),
        ("LLM Model A wins %", "llm_a_wins", ".1f"),
        ("LLM Model B wins %", "llm_b_wins", ".1f"),
        ("LLM Ties %", "llm_ties", ".1f"),
    ]

    for label, key, fmt in rows:
        row = f"{label:<30}"
        for name in judge_names:
            val = all_metrics[name].get(key, 0)
            if fmt == "d":
                row += f"{val:>30}"
            elif fmt.endswith("f"):
                suffix = "%" if "rate" in key or "wins" in key or "Ties" in key else ""
                row += f"{val:>29{fmt}}{suffix}"
            else:
                row += f"{val:>30{fmt}}"
        print(row)

    print("=" * 90)


if __name__ == "__main__":
    main()
