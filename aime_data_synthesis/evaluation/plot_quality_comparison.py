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
Generate AIME problem quality comparison bar chart
For paper figures - academic style
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import seaborn as sns

# Set academic paper style
plt.style.use("seaborn-v0_8-paper")
sns.set_palette("Set2")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.linewidth": 1.2,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2,
        "patch.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "axes.unicode_minus": False,
    }
)


def load_evaluation_results():
    """Load evaluation results: prioritize loading complete version, otherwise fallback to old version"""
    base = Path(__file__).parent
    complete = base / "llm_judge_all_results_complete.json"
    legacy = base / "llm_judge_all_results.json"
    if complete.exists():
        with open(complete, "r", encoding="utf-8") as f:
            return json.load(f)
    with open(legacy, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_overall_quality_comparison(data, output_dir):
    """Plot overall quality comparison bar chart - academic style"""
    # Extract data
    datasets = ["Generated", "AIME 2024", "AIME 2025"]
    scores = [
        data["generated"]["statistics"]["total"]["mean"],
        data["aime_2024"]["statistics"]["total"]["mean"],
        data["aime_2025"]["statistics"]["total"]["mean"],
    ]
    stds = [
        data["generated"]["statistics"]["total"]["std"],
        data["aime_2024"]["statistics"]["total"]["std"],
        data["aime_2025"]["statistics"]["total"]["std"],
    ]

    # Sample count
    n_samples = [
        len(data["generated"]["results"]),
        len(data["aime_2024"]["results"]),
        len(data["aime_2025"]["results"]),
    ]

    # Academic style colors (soft but professional)
    colors = [
        "#E74C3C",
        "#3498DB",
        "#2ECC71",
    ]  # Professional color scheme: red, blue, green

    # Create chart
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(datasets))
    width = 0.55

    # Plot bar chart
    bars = ax.bar(
        x,
        scores,
        width,
        yerr=stds,
        capsize=6,
        color=colors,
        alpha=0.85,
        edgecolor="black",
        linewidth=1.5,
        error_kw={"linewidth": 2, "ecolor": "black", "alpha": 0.6},
    )

    # Display values and sample counts above bars
    for i, (bar, score, std, n) in enumerate(zip(bars, scores, stds, n_samples)):
        height = bar.get_height()
        # Display score ± standard deviation
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + std + 0.25,
            f"{score:.2f}±{std:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
        # Display sample count
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height / 2,
            f"n={n}",
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold",
        )

    # Set labels and title
    ax.set_xlabel("Dataset", fontsize=13, fontweight="bold")
    ax.set_ylabel("Overall Quality Score", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=12)
    ax.set_ylim(0, 11.5)

    # Add grid lines (more refined)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, linewidth=0.8)
    ax.set_axisbelow(True)

    # Add reference line (target score line)
    ax.axhline(
        y=7.5,
        color="gray",
        linestyle=":",
        linewidth=2.5,
        alpha=0.7,
        label="Target Threshold (7.5)",
        zorder=0,
    )
    ax.legend(fontsize=10, loc="lower right", framealpha=0.95, edgecolor="black")

    # Add border
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    plt.tight_layout()
    output_path = output_dir / "quality_comparison_overall.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Overall quality comparison chart saved: {output_path}")

    # Also save PDF version (commonly used in academic papers)
    output_path_pdf = output_dir / "quality_comparison_overall.pdf"
    plt.savefig(output_path_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"PDF version saved: {output_path_pdf}")
    plt.close()


def plot_dimension_comparison(data, output_dir):
    """Plot dimension comparison bar chart - Academic style"""
    dimensions = [
        "clarity",
        "correctness",
        "difficulty",
        "answer_validity",
        "completeness",
    ]
    dimension_names = [
        "Clarity",
        "Correctness",
        "Difficulty\nMatch",
        "Answer\nValidity",
        "Completeness",
    ]

    # Extract data
    generated_scores = [
        data["generated"]["statistics"][dim]["mean"] for dim in dimensions
    ]
    aime2024_scores = [
        data["aime_2024"]["statistics"][dim]["mean"] for dim in dimensions
    ]
    aime2025_scores = [
        data["aime_2025"]["statistics"][dim]["mean"] for dim in dimensions
    ]

    # Academic style colors
    colors = ["#E74C3C", "#3498DB", "#2ECC71"]

    # Create chart
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(dimensions))
    width = 0.26

    # Plot bar chart
    bars1 = ax.bar(
        x - width,
        generated_scores,
        width,
        label="Generated",
        color=colors[0],
        alpha=0.85,
        edgecolor="black",
        linewidth=1.3,
    )
    bars2 = ax.bar(
        x,
        aime2024_scores,
        width,
        label="AIME 2024",
        color=colors[1],
        alpha=0.85,
        edgecolor="black",
        linewidth=1.3,
    )
    bars3 = ax.bar(
        x + width,
        aime2025_scores,
        width,
        label="AIME 2025",
        color=colors[2],
        alpha=0.85,
        edgecolor="black",
        linewidth=1.3,
    )

    # Display values on top of bars
    for bars, color in zip([bars1, bars2, bars3], colors):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.2,
                f"{height:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    # Set labels and title
    ax.set_xlabel("Quality Dimension", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score (1-10 scale)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(dimension_names, fontsize=11)
    ax.set_ylim(0, 11.5)

    # Add legend
    ax.legend(
        fontsize=11,
        loc="upper right",
        framealpha=0.95,
        edgecolor="black",
        ncol=3,
        columnspacing=1.5,
    )

    # Add grid lines
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, linewidth=0.8)
    ax.set_axisbelow(True)

    # Add border
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    plt.tight_layout()
    output_path = output_dir / "quality_comparison_dimensions.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"✅ Dimension comparison chart saved: {output_path}")

    # Save PDF version
    output_path_pdf = output_dir / "quality_comparison_dimensions.pdf"
    plt.savefig(output_path_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"✅ PDF version saved: {output_path_pdf}")
    plt.close()


def main():
    """Main function"""
    print("\n📊 Generating AIME quality comparison charts...")
    print("=" * 60)

    # Load data
    data = load_evaluation_results()

    # Output directory
    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)

    # Generate charts
    plot_overall_quality_comparison(data, output_dir)
    plot_dimension_comparison(data, output_dir)

    print("=" * 60)
    print(f"✅ All charts generated! Saved in: {output_dir}")
    print("\n📝 Use the following code in LaTeX to insert images:")
    print("\\begin{figure}[htbp]")
    print("  \\centering")
    print(
        "  \\includegraphics[width=0.8\\textwidth]{figures/quality_comparison_overall.png}"
    )
    print(
        "  \\caption{Overall quality comparison between generated problems and AIME benchmarks.}"
    )
    print("  \\label{fig:quality_overall}")
    print("\\end{figure}")


if __name__ == "__main__":
    main()
