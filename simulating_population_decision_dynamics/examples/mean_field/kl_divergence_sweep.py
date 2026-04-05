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
Sweep all evaluation result CSVs in a directory, compute KL divergence
between generated and real comment label distributions, and aggregate into a
single DataFrame.

Filename pattern expected:
    {input_id}_{method}_start_{start}_n_{n}_results_{timestamp}.csv
Example:
    save_data/gpt-3.5-turbo/evaluation/4264473811_hot_start_20_n_30_results_2025-11-18_02-16-42.csv

Usage:
    python camel/examples/mean_field/kl_divergence_sweep.py \
      --eval_dir save_data/gpt-3.5-turbo/evaluation \
      --model_name gpt-3.5-turbo \
      --base_url http://localhost:8000/v1 \
      --api_key vllm \
      --batch_size 8 \
      --output kl_summary.csv
"""

from __future__ import annotations

import argparse
import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional

import pandas as pd

from camel.rl.mean_field.evaluate import call_agent_for_evaluation
from camel.rl.nlrl.weibo_factories import create_weibo_actor_agent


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
        "--eval_dir",
        type=str,
        required=True,
        help="Directory containing evaluation CSVs.",
    )
    parser.add_argument("--model_name", type=str, default="gpt-3.5-turbo")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api_key", type=str, default="vllm")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--output",
        type=str,
        default="kl_summary.csv",
        help="Where to save aggregated KL results.",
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


def collapse_keywords(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value)


def count_labels(records: List[Dict], key: str) -> Counter:
    c: Counter = Counter()
    for r in records:
        val = r.get(key, "")
        if key == "keywords":
            val = collapse_keywords(val)
        c[str(val)] += 1
    return c


def parse_filename(path: str) -> Dict[str, Optional[str]]:
    """
    Extract input_id, method, start, n, timestamp from filename.
    """
    name = os.path.basename(path)
    # Example: 4264473811_hot_start_20_n_30_results_2025-11-18_02-16-42.csv
    pattern = r"(?P<input_id>[^_]+)_(?P<method>[^_]+)_start_(?P<start>\d+)_n_(?P<n>\d+)_results_(?P<ts>.+)\.csv"
    m = re.match(pattern, name)
    if not m:
        return {
            "input_id": None,
            "method": None,
            "start": None,
            "n": None,
            "timestamp": None,
        }
    return {
        "input_id": m.group("input_id"),
        "method": m.group("method"),
        "start": m.group("start"),
        "n": m.group("n"),
        "timestamp": m.group("ts"),
    }


def evaluate_file(path: str, agent, batch_size: int) -> Dict[str, float]:
    df = pd.read_csv(path)
    if df.empty:
        return {}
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
    metrics: Dict[str, float] = {}
    for key in LABEL_KEYS:
        p = normalize(count_labels(real_records, key))
        q = normalize(count_labels(gen_records, key))
        metrics[f"kl_{key}"] = kl_divergence(p, q)
    return metrics


def main() -> None:
    args = parse_args()
    agent = create_weibo_actor_agent(
        model_name=args.model_name,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=0.0,
    )

    csv_paths = sorted(
        [
            os.path.join(args.eval_dir, f)
            for f in os.listdir(args.eval_dir)
            if f.endswith(".csv")
        ]
    )

    rows = []
    for path in csv_paths:
        meta = parse_filename(path)
        metrics = evaluate_file(path, agent, args.batch_size)
        row = {
            "path": path,
            **meta,
            **metrics,
        }
        rows.append(row)
        print(f"[DONE] {path}")

    if not rows:
        print("No CSV files found.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(f"Saved KL summary to {args.output}")


if __name__ == "__main__":
    main()
