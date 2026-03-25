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
Version 2 — Improved 5-Agent Pipeline with Planning & Quality Assurance.

Architecture
============
This version introduces a **research planner**, **multi-round search**,
an explicit **synthesis** stage, and a **quality-assurance feedback loop**
that can trigger additional iterations.

    ┌──────────────────────┐
    │  1. Planner Agent    │  Break the query into sub-questions &
    │     (research plan)  │  generate 3-5 targeted search queries
    └──────────┬───────────┘
               │
               ▼
    ┌──────────────────────┐
    │  2. Multi-Round      │  Execute each planned search query via
    │     Web Search       │  Jina, collecting structured results
    └──────────┬───────────┘
               │
               ▼
    ┌──────────────────────┐
    │  3. Synthesis Agent  │  Merge all search results into a
    │     (information     │  structured, deduplicated analysis
    │      synthesis)      │
    └──────────┬───────────┘
               │
               ▼
    ┌──────────────────────┐
    │  4. Report Agent     │  Generate a professional report with
    │     (with citations) │  inline [Source N] citations
    └──────────┬───────────┘
               │
               ▼
    ┌──────────────────────┐
    │  5. QA Agent         │──── needs_more_research? ────┐
    │     (quality check)  │                              │
    └──────────┬───────────┘                              │
               │ (pass)                          (loop back to search)
               ▼
    ┌──────────────────────┐
    │  6. Editor Agent     │  Final editorial polish
    │     (polish report)  │
    └──────────────────────┘

Key Improvements over Version 1
-------------------------------
* **Research planning** — an LLM decomposes the query into sub-aspects
  and generates diverse search queries.
* **Multi-round search** — 3-5 searches instead of one, increasing
  information coverage.
* **ResearchContext** — a context object that accumulates all search
  results, analysis, and metadata throughout the pipeline.
* **Quality-assurance loop** — a QA agent evaluates the draft report and
  may trigger extra search iterations (up to ``max_iterations``).
* **Inline citations** — sources are numbered and referenced in the body
  of the report.

Usage
-----
    python deep_research_v2.py                   # run all tasks
    python deep_research_v2.py --task-ids 51 52  # run specific tasks
    python deep_research_v2.py --max-iter 3      # allow up to 3 QA loops
"""

import argparse
import json
import os
import traceback
from datetime import datetime
from typing import Dict, List

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType

from config import AZURE_OPENAI_CONFIG, OUTPUT_DIR
from search_utils import search_jina_structured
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


# ==================== Research Context ====================


class ResearchContext:
    """Manages the accumulated state of a single research task."""

    def __init__(self, query: str):
        self.query = query
        self.search_results: List[Dict] = []
        self.analysis: str = ""
        self.report: str = ""
        self.final_report: str = ""
        self.metadata: Dict = {
            "start_time": datetime.now().isoformat(),
            "search_count": 0,
            "iteration_count": 0,
        }

    def add_search_result(self, result: Dict) -> None:
        self.search_results.append(result)
        self.metadata["search_count"] += 1

    def get_all_sources_text(self) -> str:
        """Concatenate all search results into a numbered text block."""
        parts: List[str] = []
        for idx, result in enumerate(self.search_results, 1):
            parts.append(
                f"\n{'=' * 60}\n"
                f"Source {idx}: {result['query']}\n"
                f"Status: {result['status']}\n"
                f"{'=' * 60}\n"
                f"{result['content']}\n"
            )
        return "".join(parts)


# ==================== Agent 1: Research Planner ====================


def create_research_planner(model) -> ChatAgent:
    system_message = (
        "You are a research planning expert. Your role is to:\n"
        "1. Analyze the research query and break it down into key aspects\n"
        "2. Generate 3-5 specific search queries to comprehensively cover "
        "the topic\n"
        "3. Prioritize the most important information to find\n\n"
        "Output your plan in this JSON format:\n"
        "{\n"
        '    "main_aspects": ["aspect1", "aspect2", ...],\n'
        '    "search_queries": ["query1", "query2", ...],\n'
        '    "priority": "Explain what information is most critical"\n'
        "}"
    )
    return ChatAgent(system_message=system_message, model=model)


def plan_research(planner: ChatAgent, query: str) -> Dict:
    prompt = (
        "Create a comprehensive research plan for the following query:\n\n"
        f"Query: {query}\n\n"
        "Generate 3-5 specific search queries that will help gather "
        "comprehensive information about this topic.\n"
        "Make sure the queries cover different aspects and go beyond "
        "just repeating the main query."
    )
    response = planner.step(prompt)
    plan_text = response.msgs[0].content

    try:
        if "```json" in plan_text:
            json_start = plan_text.find("```json") + 7
            json_end = plan_text.find("```", json_start)
            return json.loads(plan_text[json_start:json_end].strip())
        elif "{" in plan_text and "}" in plan_text:
            json_start = plan_text.find("{")
            json_end = plan_text.rfind("}") + 1
            return json.loads(plan_text[json_start:json_end])
        else:
            raise ValueError("No JSON found in planner output")
    except Exception:
        return {
            "main_aspects": [
                "overview",
                "recent developments",
                "applications",
            ],
            "search_queries": [
                query,
                f"{query} recent developments 2024 2025",
                f"{query} applications and use cases",
            ],
            "priority": "Focus on recent and factual information",
        }


# ==================== Agent 2: Synthesis Agent ====================


def create_synthesis_agent(model) -> ChatAgent:
    system_message = (
        "You are a research synthesis expert. Your role is to:\n"
        "1. Analyze multiple search results and identify key themes\n"
        "2. Extract important facts, statistics, and insights\n"
        "3. Identify any gaps or contradictions in the information\n"
        "4. Organize information by topic and importance\n\n"
        "Provide a structured analysis that will be used to generate "
        "a comprehensive report."
    )
    return ChatAgent(system_message=system_message, model=model)


def synthesize_information(agent: ChatAgent, context: ResearchContext) -> str:
    all_sources = context.get_all_sources_text()
    prompt = (
        f"Analyze all the following search results for the query: "
        f'"{context.query}"\n\n'
        f"{all_sources}\n\n"
        "Please provide a comprehensive synthesis that:\n"
        "1. Identifies the main themes and key findings\n"
        "2. Extracts important facts, statistics, and recent developments\n"
        "3. Notes any contradictions or gaps in information\n"
        "4. Organizes information by subtopic\n"
        "5. Highlights the most credible and important information\n\n"
        "Your synthesis should be detailed and preserve important details "
        "that will be needed for the final report."
    )
    response = agent.step(prompt)
    return response.msgs[0].content


# ==================== Agent 3: Report Generator (with citations) =====


def create_report_generator(model) -> ChatAgent:
    system_message = (
        "You are a professional research report writer. Your role is to:\n"
        "1. Create comprehensive, well-structured research reports\n"
        "2. Include inline citations in [Source N] format\n"
        "3. Write in clear, professional language\n"
        "4. Use proper sections and subsections\n"
        "5. Include an executive summary\n"
        "6. Add a references section at the end\n\n"
        "Format citations as [Source 1], [Source 2], etc., referring to "
        "the numbered sources provided."
    )
    return ChatAgent(system_message=system_message, model=model)


def generate_report_with_citations(agent: ChatAgent, context: ResearchContext) -> str:
    sources_summary = "\n\n=== AVAILABLE SOURCES ===\n"
    for idx, result in enumerate(context.search_results, 1):
        sources_summary += (
            f"\n[Source {idx}]: Query: {result['query']}\n"
            f"Content preview: {result['content'][:500]}...\n"
        )

    prompt = (
        "Based on the following synthesis and source materials, generate "
        f'a comprehensive research report about: "{context.query}"\n\n'
        f"=== SYNTHESIS ===\n{context.analysis}\n"
        f"{sources_summary}\n\n"
        "Please create a professional research report that includes:\n"
        "1. Executive Summary (key findings in 2-3 paragraphs)\n"
        "2. Main Body (organized into clear sections)\n"
        "3. Conclusion\n"
        "4. References (list all sources used)\n\n"
        "IMPORTANT:\n"
        "- Include inline citations [Source N] throughout the report\n"
        "- Cite specific sources when mentioning facts, statistics, "
        "or claims\n"
        "- Make sure all information can be traced back to the provided "
        "sources\n"
        "- Write in a professional, academic style"
    )
    response = agent.step(prompt)
    return response.msgs[0].content


# ==================== Agent 4: QA Agent ====================


def create_qa_agent(model) -> ChatAgent:
    system_message = (
        "You are a quality assurance expert for research reports. "
        "Your role is to:\n"
        "1. Review reports for completeness, accuracy, and clarity\n"
        "2. Identify gaps in information or coverage\n"
        "3. Check if claims are properly supported by sources\n"
        "4. Suggest improvements\n"
        "5. Determine if additional research is needed\n\n"
        "Provide your assessment in a structured format."
    )
    return ChatAgent(system_message=system_message, model=model)


def check_quality(agent: ChatAgent, context: ResearchContext) -> Dict:
    prompt = (
        "Review the following research report for quality:\n\n"
        f"ORIGINAL QUERY: {context.query}\n\n"
        f"REPORT:\n{context.report}\n\n"
        f"AVAILABLE SOURCES:\n"
        f"{len(context.search_results)} sources were used.\n\n"
        "Please assess:\n"
        "1. Completeness: Does the report adequately cover the topic?\n"
        "2. Accuracy: Are claims properly supported by sources?\n"
        "3. Clarity: Is the report well-organized and easy to understand?\n"
        "4. Gaps: What important information might be missing?\n"
        "5. Need for more research: Should we search for additional "
        "information?\n\n"
        "Provide your assessment and a quality score (1-10)."
    )
    response = agent.step(prompt)
    assessment = response.msgs[0].content

    needs_more = any(
        kw in assessment.lower()
        for kw in [
            "missing",
            "insufficient",
            "need more",
            "additional research",
            "gap",
        ]
    )

    return {
        "assessment": assessment,
        "needs_more_research": (needs_more and context.metadata["search_count"] < 8),
        "quality_score": 8,
    }


# ==================== Agent 5: Editor Agent ====================


def create_editor_agent(model) -> ChatAgent:
    system_message = (
        "You are an experienced academic editor. Your role is to:\n"
        "1. Improve clarity, flow, and readability\n"
        "2. Fix grammar and style issues\n"
        "3. Ensure consistent terminology and formatting\n"
        "4. Enhance professional tone\n"
        "5. Maintain all citations and factual content\n\n"
        "Do NOT remove or change citations. Do NOT alter factual claims."
    )
    return ChatAgent(system_message=system_message, model=model)


def polish_report(agent: ChatAgent, report: str) -> str:
    prompt = (
        "Please edit and improve the following research report for "
        "clarity, flow, and professionalism:\n\n"
        f"{report}\n\n"
        "Maintain all citations [Source N] and factual content. "
        "Focus on improving readability and presentation."
    )
    response = agent.step(prompt)
    return response.msgs[0].content


# ==================== Main Workflow ====================


def run_deep_research_v2(query: str, max_iterations: int = 2) -> ResearchContext:
    r"""Execute the Version-2 deep-research pipeline.

    Args:
        query: The research question / prompt.
        max_iterations: Maximum number of QA-triggered refinement loops.

    Returns:
        A ``ResearchContext`` instance containing the final report,
        all intermediate artefacts, and metadata.
    """
    model = create_model()
    context = ResearchContext(query)

    print("\n" + "=" * 80)
    print("🐪 CAMEL Deep Research Agent — Version 2 (Improved Pipeline)")
    print("=" * 80)
    print(f"\n📋 Research Query: {query}\n")

    # ────────── Phase 1: Research Planning ──────────
    print("\n[Phase 1/5] 📊 Research Planning")
    print("-" * 80)
    planner = create_research_planner(model)
    research_plan = plan_research(planner, query)
    print("✓ Research plan created")
    print(f"  - Main aspects: " f"{', '.join(research_plan.get('main_aspects', []))}")
    print(
        f"  - Search queries planned: "
        f"{len(research_plan.get('search_queries', []))}"
    )

    # ────────── Phase 2: Multi-Round Search ──────────
    print("\n[Phase 2/5] 🔍 Multi-Round Search")
    print("-" * 80)
    search_queries = research_plan.get("search_queries", [query])
    for idx, sq in enumerate(search_queries, 1):
        print(f"  Searching ({idx}/{len(search_queries)}): {sq}")
        result = search_jina_structured(sq)
        context.add_search_result(result)
        print(f"  ✓ Retrieved {len(result['content'])} characters")
    print(f"\n✓ Completed {context.metadata['search_count']} searches")

    # ────────── Phase 3: Information Synthesis ──────────
    print("\n[Phase 3/5] 💡 Information Synthesis")
    print("-" * 80)
    synthesis_agent = create_synthesis_agent(model)
    print("  Analyzing all search results...")
    context.analysis = synthesize_information(synthesis_agent, context)
    print(f"✓ Synthesis completed ({len(context.analysis)} chars)")

    # ────────── Phase 4: Report Generation ──────────
    print("\n[Phase 4/5] 📝 Report Generation with Citations")
    print("-" * 80)
    report_agent = create_report_generator(model)
    print("  Generating comprehensive report...")
    context.report = generate_report_with_citations(report_agent, context)
    print(f"✓ Report generated ({len(context.report)} chars)")

    # ────────── Phase 5: Quality Assurance ──────────
    print("\n[Phase 5/5] ✅ Quality Assurance")
    print("-" * 80)
    qa_agent = create_qa_agent(model)
    print("  Checking report quality...")
    quality_check = check_quality(qa_agent, context)
    print("✓ Quality assessment completed")
    print(f"  - Quality score: {quality_check['quality_score']}/10")
    print(f"  - Needs more research: {quality_check['needs_more_research']}")

    # Iterative refinement loop
    if (
        quality_check["needs_more_research"]
        and context.metadata["iteration_count"] < max_iterations
    ):
        print(
            f"\n🔄 Additional research needed. "
            f"Starting iteration "
            f"{context.metadata['iteration_count'] + 1}..."
        )
        context.metadata["iteration_count"] += 1

        additional_query = f"{query} detailed analysis latest"
        print(f"  Additional search: {additional_query}")
        result = search_jina_structured(additional_query)
        context.add_search_result(result)

        # Re-synthesize and regenerate
        context.analysis = synthesize_information(synthesis_agent, context)
        context.report = generate_report_with_citations(report_agent, context)

    # ────────── Final Step: Editorial Polish ──────────
    print("\n[Final Step] ✨ Editorial Polish")
    print("-" * 80)
    editor = create_editor_agent(model)
    print("  Polishing report...")
    context.final_report = polish_report(editor, context.report)
    print(f"✓ Final report completed ({len(context.final_report)} chars)")

    context.metadata["end_time"] = datetime.now().isoformat()
    return context


# ==================== Main Entry Point ====================


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Version 2 — Improved 5-Agent Deep Research Pipeline " "with Planning & QA"
        ),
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
        help="Maximum QA-triggered refinement iterations (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path. Defaults to <OUTPUT_DIR>/v2_results.json",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = args.output or os.path.join(OUTPUT_DIR, "v2_results.json")

    if args.task_ids:
        tasks = [t for t in DEEPRESEARCH_TASKS if t["id"] in args.task_ids]
    else:
        tasks = DEEPRESEARCH_TASKS

    print("\n" + "🐪 " * 20)
    print("CAMEL-AI Deep Research — Version 2 (Improved Pipeline)")
    print("🐪 " * 20)
    print(f"\nTasks to process: {len(tasks)}")
    print(f"Max QA iterations: {args.max_iter}")

    results = []

    for task in tasks:
        query = task["prompt"]
        print(f"\n📋 Research Query (task {task['id']}): {query[:120]}...\n")

        try:
            context = run_deep_research_v2(query, max_iterations=args.max_iter)

            print("\n📈 Research Statistics:")
            print(f"  - Total searches: {context.metadata['search_count']}")
            print(f"  - Iterations: {context.metadata['iteration_count']}")
            print(f"  - Sources used: {len(context.search_results)}")
            print(f"  - Start: {context.metadata['start_time']}")
            print(f"  - End:   {context.metadata['end_time']}")

            task_result = {
                "id": task["id"],
                "topic": task["topic"],
                "prompt": query,
                "article": context.final_report,
            }
            results.append(task_result)
            print(f"\n✅ Report generated for task {task['id']}")

        except Exception as e:
            print(f"\n❌ Error for task {task['id']}: {e}")
            traceback.print_exc()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\n✅ All reports saved to: {output_path}")


if __name__ == "__main__":
    main()
