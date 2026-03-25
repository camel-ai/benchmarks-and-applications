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
import asyncio
import argparse
import json
from datetime import datetime
import os
import pandas as pd
import sys

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from camel.environments.weibo_mean_field_env import WeiboMeanFieldEnv
from camel.rl.nlrl.weibo_factories import (
    create_weibo_actor_agent,
    create_weibo_mean_field_agent,
)
from camel.rl.mean_field.rollout import Rollout, run_rollout


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comment_n", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--simulation_start", type=int, default=10)
    parser.add_argument("--alg", type=str, default="mf")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--file_name", type=str, default="retirement")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load data
    # Path is relative to the project root (camel-project)
    data_path = f"data/rumdect/Weibo/test/{args.file_name}.json"
    with open(data_path, "r", encoding="utf-8") as f:
        tweets = json.load(f)

    # Initialize environment
    env = WeiboMeanFieldEnv(
        tweets=tweets,
        comment_n=args.comment_n,
        batch_size=args.batch_size,
        simulation_start=args.simulation_start,
        alg=args.alg,
    )

    # Initialize agents
    actor = create_weibo_actor_agent()
    mean_field_agent = create_weibo_mean_field_agent()

    # Run rollout
    rollout = Rollout(actor, mean_field_agent, env)
    trace = asyncio.run(run_rollout(rollout))

    # Save results
    results_df = pd.DataFrame([record.to_dict() for record in trace])
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = f"save_data/{args.model}/evaluation/"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(
        output_dir,
        f"{args.file_name}_{args.alg}_start_{args.simulation_start}_n_{args.comment_n}_results_{current_time}.csv",
    )
    results_df.to_csv(output_file, index=False)
    print(f"Evaluation results saved to {output_file}")


if __name__ == "__main__":
    main()
