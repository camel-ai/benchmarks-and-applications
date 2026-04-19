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
Compute multiple similarity/quality metrics between generated and real comment
sequences for Weibo mean-field outputs.

Metrics:
1) KL divergence (distributional) over label sequences.
2) Wasserstein distance on label indices (1D), averaged across the sequence.
3) Dynamic Time Warping (DTW) distance between label index sequences.
4) Negative Log-Likelihood (NLL): -avg log-prob of ground-truth actions if available.
5) Macro F1 and 6) Micro F1: classification accuracy comparing generated labels
   to real labels for a chosen label key.

Labels are obtained via the mean-field evaluation prompt (call_agent_for_evaluation).

Usage:
    python camel/examples/mean_field/combined_metrics_eval.py \
      --files path1.csv,path2.csv \
      --label_key stance \
      --model_name gpt-3.5-turbo \
      --base_url http://localhost:8000/v1 \
      --api_key vllm \
      --batch_size 8
"""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import pandas as pd

from camel.rl.mean_field.evaluate import call_agent_for_evaluation
from camel.rl.nlrl.weibo_factories import create_weibo_actor_agent
from tqdm import tqdm
from loguru import logger


LABEL_KEYS = [
    "rumor",
    "sentiment_state",
    "sentiment_tendency",
    "behavior_type",
    "stance",
    "belief_degree",
    "keywords",
    "subjectivity",
    "intent_classification",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--files",
        type=str,
        default=None,
        help="Comma-separated CSV paths. If not set, use --eval_dir.",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default=None,
        help="Directory of CSVs to sweep (like kl_divergence_sweep).",
    )
    parser.add_argument(
        "--label_key",
        type=str,
        default="stance",
        choices=LABEL_KEYS,
        help="Label dimension used for sequence-based metrics/F1.",
    )
    parser.add_argument("--model_name", type=str, default="gpt-3.5-turbo")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api_key", type=str, default="vllm")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output", type=str, default="combined_metrics.csv")
    parser.add_argument(
        "--detail_dir",
        type=str,
        default=None,
        help="If set, write per-comment metrics to this directory.",
    )
    return parser.parse_args()


def kl_divergence(p: Dict[str, float], q: Dict[str, float], eps: float = 1e-8) -> float:
    keys = set(p) | set(q)
    kl = 0.0
    for k in keys:
        pk = p.get(k, 0.0)
        qk = q.get(k, 0.0)
        if pk <= 0:
            continue
        kl += pk * math.log(pk / (qk + eps))
    return kl


def normalize(counter: Counter, smoothing: float = 1e-6) -> Dict[str, float]:
    total = sum(counter.values()) + smoothing * len(counter)
    return {k: (v + smoothing) / total for k, v in counter.items()}


def label_to_index(labels: List[str]) -> Dict[str, int]:
    uniq = sorted(set(labels))
    return {lbl: idx for idx, lbl in enumerate(uniq)}


def wasserstein_1d(seq1: List[int], seq2: List[int]) -> float:
    """Simple 1D Wasserstein distance for discrete sequences."""
    if not seq1 and not seq2:
        return 0.0
    if not seq1 or not seq2:
        return float("inf")
    s1 = sorted(seq1)
    s2 = sorted(seq2)
    # Pad shorter list
    if len(s1) < len(s2):
        s1 += [s1[-1]] * (len(s2) - len(s1))
    elif len(s2) < len(s1):
        s2 += [s2[-1]] * (len(s1) - len(s2))
    return sum(abs(a - b) for a, b in zip(s1, s2)) / len(s1)


def dtw_distance(seq1: List[int], seq2: List[int]) -> float:
    n, m = len(seq1), len(seq2)
    if n == 0 or m == 0:
        return float("inf")
    dp = [[float("inf")] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(seq1[i - 1] - seq2[j - 1])
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m] / (n + m)


def macro_micro_f1(
    true_labels: List[str], pred_labels: List[str]
) -> Tuple[float, float]:
    if len(true_labels) != len(pred_labels):
        logger.warning(
            f"Mismatched label lengths for F1: true={len(true_labels)} "
            f"pred={len(pred_labels)}; truncating to the shorter sequence."
        )
        limit = min(len(true_labels), len(pred_labels))
        true_labels = true_labels[:limit]
        pred_labels = pred_labels[:limit]
    label_set = set(true_labels) | set(pred_labels)
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for t, p in zip(true_labels, pred_labels):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    f1_per_class = []
    total_tp = total_fp = total_fn = 0
    for lbl in label_set:
        total_tp += tp[lbl]
        total_fp += fp[lbl]
        total_fn += fn[lbl]
        precision = tp[lbl] / (tp[lbl] + fp[lbl] + 1e-8)
        recall = tp[lbl] / (tp[lbl] + fn[lbl] + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        f1_per_class.append(f1)
    macro_f1 = sum(f1_per_class) / len(f1_per_class) if f1_per_class else 0.0
    micro_precision = total_tp / (total_tp + total_fp + 1e-8)
    micro_recall = total_tp / (total_tp + total_fn + 1e-8)
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall + 1e-8)
    )
    return macro_f1, micro_f1


def count_labels(records: List[Dict], key: str) -> Counter:
    c = Counter()
    for r in records:
        val = r.get(key, "")
        c[str(val)] += 1
    return c


def evaluate_file(
    path: str, agent, batch_size: int, label_key: str
) -> Dict[str, float]:
    print(f"path: {path}")
    df = pd.read_csv(path)
    if df.empty:
        return {}, None
    topic = str(df["topic"].iloc[0]) if "topic" in df.columns else ""

    real_records = call_agent_for_evaluation(
        agent=agent,
        topic=topic,
        comments=df["real_comment"].tolist(),
        batch_size=batch_size,
    )
    gen_records = call_agent_for_evaluation(
        agent=agent,
        topic=topic,
        comments=df["generated_comment"].tolist(),
        batch_size=batch_size,
    )

    # Distribution metrics over the chosen label_key
    logger.info(f"Evaluating file: {path}")
    logger.info(f"real_records: {real_records}")
    logger.info(f"gen_records: {gen_records}")
    metrics = {}
    for label_key in LABEL_KEYS:
        p = normalize(count_labels(real_records, label_key))
        q = normalize(count_labels(gen_records, label_key))
        kl = kl_divergence(p, q)

        # Sequence metrics on label_key
        real_seq = [str(r.get(label_key, "")) for r in real_records]
        gen_seq = [str(r.get(label_key, "")) for r in gen_records]
        label_idx = label_to_index(real_seq + gen_seq)
        real_idx_seq = [label_idx[x] for x in real_seq]
        gen_idx_seq = [label_idx[x] for x in gen_seq]
        wdist = wasserstein_1d(real_idx_seq, gen_idx_seq)
        dtw = dtw_distance(real_idx_seq, gen_idx_seq)

        # F1 metrics
        macro_f1, micro_f1 = macro_micro_f1(real_seq, gen_seq)

        # NLL: use real_comment_log_prob if available, otherwise log_prob
        if "real_comment_log_prob" in df.columns:
            log_probs = df["real_comment_log_prob"].dropna().tolist()
        else:
            log_probs = (
                df["log_prob"].dropna().tolist() if "log_prob" in df.columns else []
            )
        nll = -sum(log_probs) / len(log_probs) if log_probs else float("nan")

        metrics_label_key = {
            "kl": kl,
            "wasserstein": wdist,
            "dtw": dtw,
            "nll": nll,
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
        }
        metrics.update({f"{label_key}_{k}": v for k, v in metrics_label_key.items()})
        # Per-comment details (match + labels)
        detail_rows = []
        for idx, (r_lbl, g_lbl) in enumerate(zip(real_seq, gen_seq)):
            detail_rows.append(
                {
                    "label_key": label_key,
                    "idx": idx,
                    "real_label": r_lbl,
                    "gen_label": g_lbl,
                    "match": int(r_lbl == g_lbl),
                    "real_comment": df["real_comment"].iloc[idx]
                    if idx < len(df)
                    else "",
                    "generated_comment": df["generated_comment"].iloc[idx]
                    if idx < len(df)
                    else "",
                    "real_comment_log_prob": df["real_comment_log_prob"].iloc[idx]
                    if "real_comment_log_prob" in df.columns and idx < len(df)
                    else None,
                    "log_prob": df["log_prob"].iloc[idx]
                    if "log_prob" in df.columns and idx < len(df)
                    else None,
                }
            )

    return metrics, pd.DataFrame(detail_rows)


def parse_meta(path: str) -> Dict[str, str]:
    name = os.path.basename(path)
    # Example: 4264473811_hot_start_20_n_30_results_2025-11-18_02-16-42.csv
    pattern = r"(?P<input_id>[^_]+)_(?P<method>[^_]+)_start_(?P<start>\d+)_n_(?P<n>\d+)_results_(?P<ts>.+)\.csv"
    import re

    m = re.match(pattern, name)
    if not m:
        return {"input_id": "", "method": "", "start": "", "n": "", "timestamp": ""}
    return {
        "input_id": m.group("input_id"),
        "method": m.group("method"),
        "start": m.group("start"),
        "n": m.group("n"),
        "timestamp": m.group("ts"),
    }


def main() -> None:
    args = parse_args()
    agent = create_weibo_actor_agent(
        model_name=args.model_name,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=0.0,
    )
    if args.files:
        paths = [p.strip() for p in args.files.split(",") if p.strip()]
    elif args.eval_dir:
        paths = sorted(
            [
                os.path.join(args.eval_dir, f)
                for f in os.listdir(args.eval_dir)
                if f.endswith(".csv")
            ]
        )
    else:
        raise ValueError("Please provide --files or --eval_dir.")
    rows = []
    for path in tqdm(paths, desc="Evaluating files"):
        metrics, detail_df = evaluate_file(path, agent, args.batch_size, args.label_key)
        meta = parse_meta(path)
        row = {"path": path, "label_key": args.label_key, **meta, **metrics}
        rows.append(row)
        # write per-comment metrics if requested
        if args.detail_dir:
            os.makedirs(args.detail_dir, exist_ok=True)
            detail_path = os.path.join(
                args.detail_dir,
                os.path.basename(path).replace(".csv", f"_{args.label_key}_detail.csv"),
            )
            detail_df.to_csv(detail_path, index=False)
            print(f"[DETAIL] saved per-comment metrics to {detail_path}")
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(f"Saved metrics to {args.output}")


if __name__ == "__main__":
    main()
