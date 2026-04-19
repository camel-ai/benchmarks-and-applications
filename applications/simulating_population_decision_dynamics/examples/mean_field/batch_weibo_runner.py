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
Run multiple Weibo mean-field baselines in batch.

Example:
    python camel/examples/mean_field/batch_weibo_runner.py \
        --file_names retirement,bank \
        --algs mf,hot,pre \
        --model gpt-4o-mini \
        --comment_n 30 \
        --batch_size 10 \
        --simulation_start 10
"""

import argparse
import asyncio
import json
import os
from datetime import datetime
from typing import Iterable, List

import pandas as pd

from camel.environments.weibo_mean_field_env import WeiboMeanFieldEnv
from camel.rl.mean_field.rollout import Rollout, run_rollout
from camel.rl.nlrl.weibo_factories import (
    create_weibo_actor_agent,
    create_weibo_mean_field_agent,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file_names",
        type=str,
        default="retirement",
        help="Comma-separated list of test file names (no .json suffix).",
    )
    parser.add_argument(
        "--algs",
        type=str,
        default="mf",
        help="Comma-separated list of algs to run, e.g., mf,stateless,hot,pre,mf_w_inter.",
    )
    parser.add_argument("--comment_n", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--simulation_start", type=int, default=10)
    parser.add_argument("--model", type=str, default="gpt-3.5-turbo")
    parser.add_argument(
        "--base_url",
        type=str,
        default="http://localhost:8003/v1",
        help="OpenAI-compatible endpoint serving the model.",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="vllm",
        help="API key for the OpenAI-compatible endpoint.",
    )
    return parser.parse_args()


def load_tweets(file_name: str) -> List[dict]:
    data_path = f"./data/rumdect/Weibo/test/{file_name}.json"
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


async def run_one(file_name: str, alg: str, args: argparse.Namespace) -> pd.DataFrame:
    tweets = load_tweets(file_name)
    env = WeiboMeanFieldEnv(
        tweets=tweets,
        comment_n=args.comment_n,
        batch_size=args.batch_size,
        simulation_start=args.simulation_start,
        alg=alg,
    )

    actor = create_weibo_actor_agent(
        model_name=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
    )
    mean_field_agent = create_weibo_mean_field_agent(
        model_name=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
    )

    rollout = Rollout(actor, mean_field_agent, env)
    trace = await run_rollout(rollout)
    df = pd.DataFrame([record.to_dict() for record in trace])
    return df


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_results(
    df: pd.DataFrame, file_name: str, alg: str, args: argparse.Namespace
) -> str:
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = f"./save_data/{args.model}/evaluation/"
    ensure_dir(output_dir)
    output_file = os.path.join(
        output_dir,
        f"{file_name}_{alg}_start_{args.simulation_start}_n_{args.comment_n}_results_{current_time}.csv",
    )
    df.to_csv(output_file, index=False)
    return output_file


async def main_async(args: argparse.Namespace) -> None:
    file_names: Iterable[str] = [
        name.strip() for name in args.file_names.split(",") if name.strip()
    ]
    algs: Iterable[str] = [
        name.strip() for name in args.algs.split(",") if name.strip()
    ]

    for file_name in file_names:
        for alg in algs:
            df = await run_one(file_name, alg, args)
            out_path = save_results(df, file_name, alg, args)
            print(f"[DONE] {file_name} / {alg} -> {out_path}")


def main() -> None:
    args = parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
