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
Compute KL divergence between real and generated comment label distributions.

This script reuses the mean-field evaluation prompt (nine-way labeling) to
classify both real_comment and generated_comment, then compares distributions
per label dimension using KL divergence.

Usage:
    python camel/examples/mean_field/kl_divergence_eval.py \
        --files camel/save_data/save_data/gpt-3.5-turbo/evaluation/5484516113_hot_start_10_n_30_results_2025-11-18_01-28-40.csv \
        --model_name gpt-3.5-turbo \
        --base_url http://localhost:8000/v1 \
        --api_key vllm \
        --batch_size 8
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from typing import Dict, Iterable, List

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
        "--files",
        type=str,
        required=True,
        help="Comma-separated CSV paths to evaluate.",
    )
    parser.add_argument("--model_name", type=str, default="gpt-3.5-turbo")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api_key", type=str, default="vllm")
    parser.add_argument("--batch_size", type=int, default=8)
    return parser.parse_args()


def kl_divergence(p: Dict[str, float], q: Dict[str, float], eps: float = 1e-8) -> float:
    """KL(p||q) with small epsilon smoothing."""
    all_keys = set(p) | set(q)
    kl = 0.0
    for k in all_keys:
        pk = p.get(k, 0.0)
        qk = q.get(k, 0.0)
        if pk <= 0:
            continue
        kl += pk * math.log(pk / (qk + eps))
    return kl


def normalize(counter: Counter, smoothing: float = 1e-6) -> Dict[str, float]:
    total = sum(counter.values()) + smoothing * len(counter)
    return {k: (v + smoothing) / total for k, v in counter.items()}


def collapse_keywords(value: Iterable[str]) -> str:
    """Convert keyword list to a single token for counting."""
    if not value:
        return ""
    if isinstance(value, str):
        return value
    # take first keyword as representative
    return str(list(value)[0] if value else "")


def count_labels(records: List[Dict], key: str) -> Counter:
    c = Counter()
    for r in records:
        val = r.get(key, "")
        if key == "keywords":
            val = collapse_keywords(val)
        if val is None:
            val = ""
        c[str(val)] += 1
    return c


def evaluate_file(
    path: str,
    agent,
    batch_size: int,
) -> Dict[str, float]:
    df = pd.read_csv(path)
    topic = str(df["topic"].iloc[0]) if "topic" in df.columns and not df.empty else ""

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

    results: Dict[str, float] = {}
    for key in LABEL_KEYS:
        p = normalize(count_labels(real_records, key))
        q = normalize(count_labels(gen_records, key))
        results[f"kl_{key}"] = kl_divergence(p, q)
    return results


def main() -> None:
    args = parse_args()
    agent = create_weibo_actor_agent(
        model_name=args.model_name,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=0.0,
    )

    paths = [p.strip() for p in args.files.split(",") if p.strip()]
    for path in paths:
        metrics = evaluate_file(path, agent, args.batch_size)
        print(f"\nFile: {path}")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
