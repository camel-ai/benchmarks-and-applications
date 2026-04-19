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
Unified entry point for running CAMEL Deep Research benchmarks.

Examples
--------
    # Run all tasks with Version 1 (simple pipeline)
    python run.py --version 1

    # Run all tasks with Version 2 (improved pipeline)
    python run.py --version 2

    # Run specific tasks with Version 2
    python run.py --version 2 --task-ids 51 52 53

    # Run Version 2 with custom QA iterations
    python run.py --version 2 --max-iter 3

    # Specify output file
    python run.py --version 1 --output results_v1.json
"""

import argparse
import json
import os
import sys
import traceback

from config import OUTPUT_DIR
from tasks import DEEPRESEARCH_TASKS


def main():
    parser = argparse.ArgumentParser(
        description="CAMEL Deep Research Benchmark Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Environment Variables (required):\n"
            "  AZURE_OPENAI_API_KEY       Azure OpenAI API key\n"
            "  AZURE_OPENAI_BASE_URL      Azure OpenAI endpoint URL\n"
            "  JINA_API_KEY               Jina Search API key\n\n"
            "Optional Environment Variables:\n"
            "  AZURE_MODEL_TYPE           Model name (default: gpt-4.1)\n"
            "  AZURE_DEPLOYMENT_NAME      Azure deployment (default: gpt-4.1)\n"
            "  AZURE_API_VERSION          API version (default: 2025-04-01-preview)\n"
            "  OUTPUT_DIR                 Output directory (default: ./outputs)\n"
        ),
    )
    parser.add_argument(
        "--version",
        type=int,
        choices=[1, 2],
        required=True,
        help="Pipeline version to run: 1 (simple) or 2 (improved).",
    )
    parser.add_argument(
        "--task-ids",
        nargs="*",
        type=int,
        default=None,
        help="IDs of specific tasks to run (e.g. 51 52). Defaults to all.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=2,
        help="[V2 only] Max QA refinement iterations (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path.",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Filter tasks
    if args.task_ids:
        tasks = [t for t in DEEPRESEARCH_TASKS if t["id"] in args.task_ids]
        if not tasks:
            print(f"❌ No tasks found with IDs: {args.task_ids}")
            sys.exit(1)
    else:
        tasks = DEEPRESEARCH_TASKS

    # Default output path
    if args.output is None:
        args.output = os.path.join(OUTPUT_DIR, f"v{args.version}_results.json")

    print("\n" + "🐪 " * 20)
    print("CAMEL-AI Deep Research Benchmark")
    print("🐪 " * 20)
    print(f"\n  Pipeline version : V{args.version}")
    print(f"  Tasks to process : {len(tasks)}")
    print(f"  Output file      : {args.output}")
    if args.version == 2:
        print(f"  Max QA iterations: {args.max_iter}")

    # Import and run the selected version
    results = []

    if args.version == 1:
        from deep_research_v1 import run_deep_research_v1

        for task in tasks:
            query = task["prompt"]
            print(f"\n📋 Task {task['id']} [{task['topic']}]: " f"{query[:100]}...\n")
            try:
                report = run_deep_research_v1(query)
                results.append(
                    {
                        "task_id": task["id"],
                        "topic": task["topic"],
                        "prompt": query,
                        "report": report,
                    }
                )
                print(f"✅ Task {task['id']} completed")
            except Exception as e:
                print(f"❌ Task {task['id']} failed: {e}")
                traceback.print_exc()

    elif args.version == 2:
        from deep_research_v2 import run_deep_research_v2

        for task in tasks:
            query = task["prompt"]
            print(f"\n📋 Task {task['id']} [{task['topic']}]: " f"{query[:100]}...\n")
            try:
                context = run_deep_research_v2(query, max_iterations=args.max_iter)
                results.append(
                    {
                        "id": task["id"],
                        "topic": task["topic"],
                        "prompt": query,
                        "article": context.final_report,
                    }
                )
                print(f"✅ Task {task['id']} completed")
            except Exception as e:
                print(f"❌ Task {task['id']} failed: {e}")
                traceback.print_exc()

    # Persist results
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\n{'=' * 60}")
    print(f"✅ {len(results)}/{len(tasks)} reports saved to: {args.output}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
