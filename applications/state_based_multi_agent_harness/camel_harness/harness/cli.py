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
"""Command line interface for CamelHarness."""

from __future__ import annotations

import argparse
import json

from camel_harness.harness.multi import run_multi
from camel_harness.harness.single import run_single
from camel_harness.harness.tool import run_tool


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "single":
        metadata = run_single(
            task=args.task,
            model_url=args.model_url,
            system_message=args.system_message,
            api_key=args.api_key,
        )
        print(json.dumps(metadata, ensure_ascii=False, indent=2, default=str))
        return

    if args.command == "multi":
        metadata = run_multi(
            task=args.task,
            model_url=args.model_url,
            system_message=args.system_message,
            api_key=args.api_key,
            max_iteration=args.max_iteration,
            worker_max_iteration=args.worker_max_iteration,
        )
        print(json.dumps(metadata, ensure_ascii=False, indent=2, default=str))
        return

    if args.command == "tool":
        metadata = run_tool(
            task=args.task,
            model_url=args.model_url,
            system_message=args.system_message,
            api_key=args.api_key,
            max_rounds=args.max_rounds,
            worker_max_iteration=args.worker_max_iteration,
        )
        print(json.dumps(metadata, ensure_ascii=False, indent=2, default=str))
        return

    parser.print_help()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="camel-harness",
        description="CAMEL harness for single-, multi-, and tool-workflow runs.",
    )
    subparsers = parser.add_subparsers(dest="command")

    single = subparsers.add_parser(
        "single",
        help="Run one CAMEL ChatAgent step.",
    )
    single.add_argument("--task", required=True, help="Task text to send to the agent.")
    single.add_argument(
        "--model-url",
        required=True,
        help="Local model server URL, for example http://localhost:8000/v1.",
    )
    single.add_argument("--system-message", help="Optional system message.")
    single.add_argument(
        "--api-key",
        default="EMPTY",
        help="API key for the local server. Defaults to EMPTY.",
    )

    multi = subparsers.add_parser(
        "multi",
        help="Run one policy-gated multi-agent orchestration step.",
    )
    multi.add_argument("--task", required=True, help="Task text to send to the agent.")
    multi.add_argument(
        "--model-url",
        required=True,
        help="Local model server URL, for example http://localhost:8000/v1.",
    )
    multi.add_argument("--system-message", help="Optional main-agent system message.")
    multi.add_argument(
        "--api-key",
        default="EMPTY",
        help="API key for the local server. Defaults to EMPTY.",
    )
    multi.add_argument(
        "--max-iteration",
        type=int,
        default=6,
        help="Maximum internal iterations for the main agent.",
    )
    multi.add_argument(
        "--worker-max-iteration",
        type=int,
        default=4,
        help="Maximum internal iterations for each worker agent.",
    )

    tool = subparsers.add_parser(
        "tool",
        help="Run the plan/execute/answer tool workflow.",
    )
    tool.add_argument("--task", required=True, help="Task text to send to the agent.")
    tool.add_argument(
        "--model-url",
        required=True,
        help="Local model server URL, for example http://localhost:8000/v1.",
    )
    tool.add_argument("--system-message", help="Optional main-agent system message.")
    tool.add_argument(
        "--api-key",
        default="EMPTY",
        help="API key for the local server. Defaults to EMPTY.",
    )
    tool.add_argument(
        "--max-rounds",
        type=int,
        default=6,
        help="Maximum main-agent plan/execute/answer iterations.",
    )
    tool.add_argument(
        "--worker-max-iteration",
        type=int,
        default=4,
        help="Maximum iterations for each worker agent.",
    )

    return parser


if __name__ == "__main__":
    main()
