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
"""Run the τ²-bench benchmark with CAMEL ChatAgents.

Usage examples:

    # Quick smoke test (3 airline tasks, 1 trial)
    python run_tau2_bench.py

    # Full airline evaluation
    python run_tau2_bench.py --domain airline --num-tasks 0 --num-trials 1

    # Retail domain with higher concurrency
    python run_tau2_bench.py --domain retail --max-concurrency 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType

from benchmark import Tau2BenchBenchmark

RESULTS_DIR = Path(__file__).parent / "results"

DOMAIN_SYSTEM_MESSAGES = {
    "airline": "You are an expert airline customer support agent.",
    "retail": "You are an expert retail customer support agent.",
    "telecom": "You are an expert telecom customer support agent.",
    "mock": "You are a helpful assistant.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run τ²-bench benchmark with CAMEL ChatAgents."
    )
    parser.add_argument(
        "--domain",
        type=str,
        default="airline",
        choices=["airline", "retail", "telecom", "mock"],
        help="Benchmark domain (default: airline)",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=3,
        help="Number of tasks to run. 0 = all tasks (default: 3)",
    )
    parser.add_argument(
        "--num-trials",
        type=int,
        default=1,
        help="Number of trials per task (default: 1)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=60,
        help="Max conversation steps per task (default: 60)",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=5,
        help="Max errors before stopping a task (default: 5)",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=5,
        help="Number of parallel workers (default: 5)",
    )
    parser.add_argument(
        "--agent-model",
        type=str,
        default="GPT_4O_MINI",
        help="ModelType enum name or model ID string (default: GPT_4O_MINI)",
    )
    parser.add_argument(
        "--user-model",
        type=str,
        default="GPT_4_1_MINI",
        help="ModelType enum name or model ID string (default: GPT_4_1_MINI)",
    )
    parser.add_argument(
        "--save-to",
        type=str,
        default=None,
        help="Directory to save results (default: ./results)",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    save_dir = Path(args.save_to) if args.save_to else RESULTS_DIR

    def resolve_model(name: str) -> ModelType | str:
        try:
            return ModelType[name]
        except KeyError:
            return name

    agent_model_type = resolve_model(args.agent_model)
    user_model_type = resolve_model(args.user_model)

    # Create assistant agent
    assistant_model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI,
        model_type=agent_model_type,
    )
    system_msg = DOMAIN_SYSTEM_MESSAGES.get(args.domain, "You are a helpful assistant.")
    assistant_agent = ChatAgent(
        system_message=system_msg,
        model=assistant_model,
    )

    # Initialize benchmark
    benchmark = Tau2BenchBenchmark(
        domain=args.domain,
        save_to=save_dir,
        user_model=user_model_type,
        user_model_platform=ModelPlatformType.OPENAI,
        user_model_config={"temperature": 0.2},
    )
    benchmark.load()

    # Run
    run_kwargs: dict = {
        "agent": assistant_agent,
        "task_split_name": "base",
        "num_trials": args.num_trials,
        "max_steps": args.max_steps,
        "max_errors": args.max_errors,
        "max_concurrency": args.max_concurrency,
        "evaluation_type": "all",
    }
    if args.num_tasks > 0:
        run_kwargs["num_tasks"] = args.num_tasks

    benchmark.run(**run_kwargs)

    # Evaluate
    metrics = benchmark.evaluate()
    print(json.dumps(metrics, indent=2))
    print(f"\nResults stored in: {save_dir}")


if __name__ == "__main__":
    main()
