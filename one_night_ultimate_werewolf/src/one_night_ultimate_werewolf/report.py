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

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd

from .metrics import bootstrap_ci


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r") as f:
        return json.load(f)


def _collect_judge_scores(judge_dir: Path) -> List[float]:
    if not judge_dir.exists():
        return []
    scores = []
    for path in sorted(judge_dir.glob("*.json")):
        data = _load_json(path)
        if "scores" in data and "overall" in data["scores"]:
            scores.append(float(data["scores"]["overall"]))
        elif "overall" in data:
            scores.append(float(data["overall"]))
    return scores


def _summarize_experiment(exp_dir: Path, seed: int = 123) -> Dict[str, Any]:
    summary = _load_json(exp_dir / "summary.json")
    scores = _collect_judge_scores(exp_dir / "judge")
    quality_mean = sum(scores) / len(scores) if scores else 0.0
    quality_ci = bootstrap_ci(scores, seed=seed) if scores else (0.0, 0.0)
    summary["discussion_quality_mean"] = quality_mean
    summary["discussion_quality_ci"] = quality_ci
    return summary


def _plot_bar(
    labels: List[str],
    values: List[float],
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color="#2a6f97")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def run_report(results_dir: Path, output_dir: Path) -> None:
    exp_names = [
        "onuw_all_single",
        "onuw_one_multi_vs_rest_single",
        "onuw_all_multi",
    ]
    summaries = []
    for name in exp_names:
        exp_dir = results_dir / name
        summaries.append(_summarize_experiment(exp_dir))

    df = pd.DataFrame(
        [
            {
                "experiment": s["experiment_name"],
                "win_rate": s["win_rate"],
                "turn_efficiency": s["turn_efficiency_mean"],
                "token_mean": s["token_mean"],
                "discussion_quality": s["discussion_quality_mean"],
            }
            for s in summaries
        ]
    )

    tables_dir = output_dir / "tables"
    figure_dir = output_dir / "figure"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(tables_dir / "onuw_metrics.csv", index=False)
    df.to_latex(tables_dir / "onuw_metrics.tex", index=False)

    _plot_bar(
        labels=list(df["experiment"]),
        values=list(df["win_rate"]),
        title="ONUW Win Rate (Test Player)",
        ylabel="Win Rate",
        out_path=figure_dir / "onuw_win_rate.png",
    )
    _plot_bar(
        labels=list(df["experiment"]),
        values=list(df["discussion_quality"]),
        title="ONUW Discussion Quality (Judge)",
        ylabel="Overall Score",
        out_path=figure_dir / "onuw_quality.png",
    )
    _plot_bar(
        labels=list(df["experiment"]),
        values=list(df["token_mean"]),
        title="ONUW Token Usage (Test Player)",
        ylabel="Total Tokens",
        out_path=figure_dir / "onuw_tokens.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--output_dir", default=".")
    args = parser.parse_args()
    run_report(Path(args.results_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
