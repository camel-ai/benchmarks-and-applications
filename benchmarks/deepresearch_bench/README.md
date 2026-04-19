# Deep Research

Two multi-agent system (MAS) architectures for automated deep research, built
on the [CAMEL-AI](https://github.com/camel-ai/camel) framework. Each version
uses CAMEL `ChatAgent` instances backed by Azure OpenAI and Jina web search to
produce comprehensive research reports from natural-language prompts.

The benchmark suite includes **50 research tasks** (IDs 51–100) spanning 20
diverse topics (Finance, Science, Software, Health, History, etc.).

---

## Architecture Overview

### Version 1 — Simple 4-Agent Linear Pipeline

A straightforward sequential pipeline where each agent handles one step:

```
Search Agent ──▶ Report Agent ──▶ Editor Agent ──▶ Citation Agent
```

| Stage | Agent | Responsibility |
|-------|-------|----------------|
| 1 | **Search Analysis** | Execute a single Jina web search, then analyse the raw results to extract key facts |
| 2 | **Report Generation** | Draft a comprehensive research report from the analysis |
| 3 | **Editor** | Improve clarity, grammar, and structure |
| 4 | **Citation** | Add academic-style inline citations and a references section |

**Strengths:** Simple, fast, low token cost.
**Limitations:** Single search query limits information coverage.

### Version 2 — Improved 5-Agent Pipeline with Planning & QA

An enhanced workflow with research planning, multi-round search, a synthesis
stage, and an iterative quality-assurance loop:

```
Planner Agent ──▶ Multi-Round Search (3-5 queries)
       │
       ▼
Synthesis Agent ──▶ Report Agent (with citations) ──▶ QA Agent ──┐
       ▲                                                         │
       └────────────── (iterate if quality < threshold) ─────────┘
                                                                 │
                                                                 ▼
                                                         Editor Agent
```

| Phase | Agent | Responsibility |
|-------|-------|----------------|
| 1 | **Planner** | Decompose the query into sub-aspects, generate 3-5 diverse search queries |
| 2 | — | Execute multiple Jina searches (one per planned query) |
| 3 | **Synthesis** | Merge and deduplicate all search results into a structured analysis |
| 4 | **Report Generator** | Produce a professional report with `[Source N]` inline citations |
| 5 | **QA** | Evaluate completeness, accuracy, and coverage; trigger re-search if needed |
| 6 | **Editor** | Final editorial polish |

**Strengths:** Much richer information coverage, quality feedback loop,
traceable citations.
**Limitations:** Higher token cost, longer execution time per task.

---

## Folder Structure

```
deepresearch_bench/
├── README.md               # This file
├── pyproject.toml          # Python dependencies (recommended format)
├── requirements.txt        # Alternative dependency specification
├── .env.example            # Required environment variables template
├── config.py               # Environment-based configuration loader
├── tasks.py                # 50 benchmark task definitions (IDs 51-100)
├── search_utils.py         # Jina search wrappers (shared by both versions)
├── deep_research_v1.py     # Version 1: Simple 4-Agent pipeline
├── deep_research_v2.py     # Version 2: Improved 5-Agent pipeline with QA loop
└── run.py                  # Unified CLI entry point
```

---

## Installation & Reproduction

### Step 1: Clone Only This Benchmark (Sparse Checkout)

Since the `benchmarks_and_applications` repository is large, use sparse
checkout to clone only this benchmark folder:

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set benchmarks/deepresearch_bench
cd benchmarks/deepresearch_bench
```

Alternatively, clone the full repository:

```bash
git clone https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications/benchmarks/deepresearch_bench
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

Or using `pyproject.toml`:

```bash
pip install .
```

### Step 3: Configure Environment Variables

Copy the example environment file and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env` with your actual API keys:

```bash
# .env
AZURE_OPENAI_API_KEY="your-azure-openai-api-key"
AZURE_OPENAI_BASE_URL="https://your-endpoint.openai.azure.com/"
AZURE_API_VERSION="2025-04-01-preview"
AZURE_DEPLOYMENT_NAME="gpt-4.1"
AZURE_MODEL_TYPE="gpt-4.1"
JINA_API_KEY="your-jina-api-key"
```

Then load them into your shell:

```bash
export $(grep -v '^#' .env | xargs)
```

Or set them directly:

```bash
export AZURE_OPENAI_API_KEY="your-azure-openai-api-key"
export AZURE_OPENAI_BASE_URL="https://your-endpoint.openai.azure.com/"
export JINA_API_KEY="your-jina-api-key"
```

### Step 4: Run Experiments

```bash
# Run all 50 tasks with Version 1 (simple 4-agent pipeline)
python run.py --version 1

# Run all 50 tasks with Version 2 (improved 5-agent pipeline with QA)
python run.py --version 2

# Run specific tasks only
python run.py --version 2 --task-ids 51 52 53

# Adjust max QA iterations (Version 2 only, default: 2)
python run.py --version 2 --max-iter 3

# Custom output path
python run.py --version 1 --output my_results.json
```

You can also run each version directly:

```bash
python deep_research_v1.py --task-ids 51 52
python deep_research_v2.py --task-ids 51 52 --max-iter 3
```

---

## Output Format

Results are saved as a JSON array in `./outputs/`.

**Version 1** output schema:

```json
{
    "task_id": 51,
    "topic": "Finance & Business",
    "prompt": "From 2020 to 2050, how many elderly ...",
    "report": "# Market Size Analysis Report ..."
}
```

**Version 2** output schema:

```json
{
    "id": 51,
    "topic": "Finance & Business",
    "prompt": "From 2020 to 2050, how many elderly ...",
    "article": "# Market Size Analysis Report ..."
}
```

---

## Benchmark Tasks

The benchmark includes 50 tasks (IDs 51–100) covering:

| Topic | Count |
|-------|-------|
| Finance & Business | 7 |
| Science & Technology | 8 |
| Software Development | 5 |
| Education & Jobs | 4 |
| Health | 4 |
| Literature | 2 |
| History | 2 |
| Hardware | 2 |
| Industrial | 2 |
| Art & Design | 2 |
| Games, Crime & Law, Entertainment, Sports, Software, Transportation, Religion, Home & Hobbies, Travel, Food & Dining, Fashion & Beauty, Social Life | 1 each |

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `AZURE_OPENAI_API_KEY` | Yes | — | Azure OpenAI API key |
| `AZURE_OPENAI_BASE_URL` | Yes | — | Azure OpenAI endpoint URL |
| `JINA_API_KEY` | Yes | — | Jina Search API key |
| `AZURE_MODEL_TYPE` | No | `gpt-4.1` | Azure model name |
| `AZURE_DEPLOYMENT_NAME` | No | `gpt-4.1` | Azure deployment name |
| `AZURE_API_VERSION` | No | `2025-04-01-preview` | Azure API version |
| `OUTPUT_DIR` | No | `./outputs` | Output directory |

---

## Acknowledgments

Built with the [CAMEL-AI](https://www.camel-ai.org/) framework.
Search powered by [Jina AI](https://jina.ai/).

## License

Apache License 2.0 — see the [CAMEL-AI](https://github.com/camel-ai/camel)
repository for details.
