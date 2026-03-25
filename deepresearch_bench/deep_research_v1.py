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
Version 1 — Simple 4-Agent Linear Pipeline for Deep Research.

Architecture
============
This version implements a straightforward sequential multi-agent workflow:

    ┌──────────────────┐     ┌──────────────────┐
    │  Search Agent     │────▶│  Report Agent     │
    │  (search+analyze) │     │  (draft report)   │
    └──────────────────┘     └────────┬─────────┘
                                      │
                                      ▼
                             ┌──────────────────┐
                             │  Editor Agent     │
                             │  (improve report) │
                             └────────┬─────────┘
                                      │
                                      ▼
                             ┌──────────────────┐
                             │  Citation Agent   │
                             │  (add references) │
                             └──────────────────┘

Agents
------
1. **Search Analysis Agent** — Executes a single web search via Jina,
   then analyses the returned text to extract key facts and insights.
2. **Report Generation Agent** — Produces a comprehensive research report
   from the analysed information.
3. **Editor Agent** — Reviews and improves the draft for clarity, grammar,
   and structure.
4. **Citation Agent** — Adds academic-style inline citations and a
   references section to the final report.

Usage
-----
    python deep_research_v1.py                   # run all tasks
    python deep_research_v1.py --task-ids 51 52  # run specific tasks
"""

import argparse
import json
import os
import traceback

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType

from config import AZURE_OPENAI_CONFIG, OUTPUT_DIR
from search_utils import search_jina_simple
from tasks import DEEPRESEARCH_TASKS


# ==================== Model Factory ====================


def create_model():
    """Create an Azure OpenAI model instance via CAMEL ModelFactory."""
    return ModelFactory.create(
        model_platform=ModelPlatformType.AZURE,
        model_type=AZURE_OPENAI_CONFIG["model_type"],
        api_key=AZURE_OPENAI_CONFIG["api_key"],
        url=AZURE_OPENAI_CONFIG["base_url"],
        api_version=AZURE_OPENAI_CONFIG["api_version"],
        azure_deployment_name=AZURE_OPENAI_CONFIG["azure_deployment_name"],
    )


# ==================== 4-Agent Pipeline ====================


def run_deep_research_v1(query: str) -> str:
    r"""Execute the Version-1 deep-research pipeline.

    The pipeline creates four CAMEL ``ChatAgent`` instances sequentially:

    1. Search & Analysis
    2. Report Generation
    3. Editing
    4. Citation

    Args:
        query: The research question / prompt.

    Returns:
        The final research report as a string.
    """

    model = create_model()

    print("=" * 80)
    print("🐪 CAMEL Deep Research Agent — Version 1 (Simple Pipeline)")
    print("=" * 80)

    # ────────── Agent 1: Search Analysis Agent ──────────
    print("\n[1/4] Creating Search Analysis Agent...")
    search_agent = ChatAgent(
        system_message=(
            "You are a research assistant specialized in analyzing "
            "search results and extracting key information."
        ),
        model=model,
    )

    print("🔍 Searching for information...")
    search_results = search_jina_simple(query)
    print(f"✓ Search completed ({len(search_results)} chars)")

    print("\n💡 Analyzing search results...")
    analysis_prompt = (
        f"Analyze the following search results and extract the most "
        f"important information about '{query}':\n\n{search_results}"
    )
    analysis_response = search_agent.step(analysis_prompt)
    analyzed_results = analysis_response.msgs[0].content
    print(f"✓ Analysis completed ({len(analyzed_results)} chars)")

    # ────────── Agent 2: Report Generation Agent ──────────
    print("\n[2/4] Creating Report Generation Agent...")
    report_gen_agent = ChatAgent(
        system_message=(
            "You are a professional report writer who creates "
            "comprehensive, well-structured research reports."
        ),
        model=model,
    )

    print("📝 Generating research report...")
    report_prompt = (
        f"Based on the following analyzed information, generate a "
        f"comprehensive research report about '{query}':\n\n"
        f"{analyzed_results}"
    )
    report_response = report_gen_agent.step(report_prompt)
    report = report_response.msgs[0].content
    print(f"✓ Report generated ({len(report)} chars)")

    # ────────── Agent 3: Editor Agent ──────────
    print("\n[3/4] Creating Editor Agent...")
    editor_agent = ChatAgent(
        system_message=(
            "You are an experienced editor who reviews and improves "
            "research reports for clarity, grammar, and structure."
        ),
        model=model,
    )

    print("✏️  Editing and improving report...")
    edit_prompt = (
        f"Please review and improve the following research report:\n\n" f"{report}"
    )
    edit_response = editor_agent.step(edit_prompt)
    improved_report = edit_response.msgs[0].content
    print(f"✓ Report edited ({len(improved_report)} chars)")

    # ────────── Agent 4: Citation Agent ──────────
    print("\n[4/4] Creating Citation Agent...")
    citation_agent = ChatAgent(
        system_message=(
            "You are a citation specialist who adds proper academic-style "
            "references and citations to research reports."
        ),
        model=model,
    )

    print("📚 Adding citations and references...")
    citation_prompt = (
        f"Please add proper academic references and citations to this "
        f"report:\n\n{improved_report}"
    )
    citation_response = citation_agent.step(citation_prompt)
    final_report = citation_response.msgs[0].content
    print(f"✓ Citations added ({len(final_report)} chars)")

    return final_report


# ==================== Main Entry Point ====================


def main():
    parser = argparse.ArgumentParser(
        description="Version 1 — Simple 4-Agent Deep Research Pipeline",
    )
    parser.add_argument(
        "--task-ids",
        nargs="*",
        type=int,
        default=None,
        help="IDs of specific tasks to run (e.g. 51 52). Defaults to all.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path. Defaults to <OUTPUT_DIR>/v1_results.json",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = args.output or os.path.join(OUTPUT_DIR, "v1_results.json")

    # Filter tasks
    if args.task_ids:
        tasks = [t for t in DEEPRESEARCH_TASKS if t["id"] in args.task_ids]
    else:
        tasks = DEEPRESEARCH_TASKS

    print("\n" + "🐪 " * 20)
    print("CAMEL-AI Deep Research — Version 1 (Simple Pipeline)")
    print("🐪 " * 20)
    print(f"\nTasks to process: {len(tasks)}")

    results = []

    for task in tasks:
        query = task["prompt"]
        print(f"\n📋 Research Query (task {task['id']}): {query[:120]}...\n")

        try:
            final_report = run_deep_research_v1(query)

            task_result = {
                "task_id": task["id"],
                "topic": task["topic"],
                "prompt": query,
                "report": final_report,
            }
            results.append(task_result)
            print(f"\n✅ Report generated for task {task['id']}")

        except Exception as e:
            print(f"\n❌ Error for task {task['id']}: {e}")
            traceback.print_exc()

    # Persist results
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\n✅ All reports saved to: {output_path}")


if __name__ == "__main__":
    main()
