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

"""Entry point for running the M3-Bench benchmark with CAMEL.

Before running this script, make sure the MCP servers configured inside
the ``mcp_servers.json`` of your Open-M3-Bench dataset are available on
the current machine.  The benchmark creates and tears down each server
automatically via the MCP client runtime.
"""

import argparse
import os

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType

from m3bench_benchmark import M3BenchBenchmark


SYSTEM_PROMPT = (
    "You are a capable multi-modal agent with access to MCP tools. "
    "Reason carefully, plan necessary MCP tool invocations, and avoid "
    "hallucinated results."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3-Bench with CAMEL.")
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="Model identifier (e.g. gpt-4o, gpt-4.1-mini).",
    )
    parser.add_argument(
        "--model_platform",
        type=str,
        default="openai",
        help="Model platform (e.g. openai, anthropic).",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Root directory of the Open-M3-Bench dataset.",
    )
    parser.add_argument(
        "--annotation",
        type=str,
        default=None,
        help="Path to annotation JSON (default: <data_dir>/test_mcp_fuzzy.json).",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="Directory containing task images (default: <data_dir>).",
    )
    parser.add_argument(
        "--mcp_config",
        type=str,
        default=None,
        help="Path to MCP server config JSON (default: <data_dir>/mcp_servers.json).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="m3bench_results.json",
        help="Output JSON file path.",
    )
    parser.add_argument("--top_tools", type=int, default=400)
    parser.add_argument("--max_step", type=int, default=6)
    parser.add_argument("--max_concurrent", type=int, default=10)
    parser.add_argument("--processes", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=32768)
    parser.add_argument(
        "--fuzzy", action="store_true", help="Enable fuzzy matching mode."
    )
    args = parser.parse_args()

    model = ModelFactory.create(
        model_platform=ModelPlatformType(args.model_platform.upper()),
        model_type=args.model,
        model_config_dict={},
    )
    agent = ChatAgent(SYSTEM_PROMPT, model)

    data_dir = os.path.abspath(args.data_dir)
    annotation_path = args.annotation or os.path.join(data_dir, "test_mcp_fuzzy.json")
    image_root = args.image_dir or data_dir
    mcp_config = args.mcp_config or os.path.join(data_dir, "mcp_servers.json")

    benchmark = M3BenchBenchmark(
        data_dir=data_dir,
        annotation_path=annotation_path,
        image_root=image_root,
        mcp_config_path=mcp_config,
        save_to=args.output,
        fuzzy=args.fuzzy,
        processes=args.processes,
        top_tools=args.top_tools,
        max_step=args.max_step,
        max_concurrent=args.max_concurrent,
        max_new_tokens=args.max_new_tokens,
    )

    result = benchmark.run(agent)
    print(f"Processed tasks: {result['total']}")
    print(f"Successful tasks: {result['success']}")


if __name__ == "__main__":
    main()
