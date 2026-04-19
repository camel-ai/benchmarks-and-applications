# CAMEL Agent-as-a-Judge

A multi-agent evaluation framework using [CAMEL-AI](https://github.com/camel-ai/camel) for evaluating AI agent outputs with AST/Graph analysis, multi-strategy trajectory search, and multimodal capabilities.

## Architecture

CAMEL Agent-as-a-Judge uses a multi-agent pipeline with specialized toolkits:

<p align="center">
  <img src="assets/CAAJ.png" alt="CAMEL Agent-as-a-Judge Architecture" width="800"/>
</p>

The pipeline flows through four sequential agents — **Planner**, **Locator**, **Evidence Collector**, and **Judge** — each interacting with a shared **Tracker** that coordinates access to the underlying toolkits (File Toolkit, Code Search, Trajectory Search, Graph/AST, Multimodal Toolkit, Text Retrieve). The final output includes the judgment decision along with Cost, Memory, and Statistics tracking.

## Features

| Capability | Description |
|------------|-------------|
| **Code Structure Analysis** | AST/Graph-based analysis for understanding code structure |
| **Multi-File Dependencies** | Full dependency graph tracing |
| **Trajectory Analysis** | 5 search strategies (BM25, embedding, fuzzy, LLM, exact) |
| **Multimodal Support** | Analyze images, videos, and PDFs |
| **Cost Tracking** | Comprehensive cost monitoring |

## Installation

### Clone (Sparse Checkout)

Since this repository is large, you can clone this benchmark folder:

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set applications/agent_as_a_judge
cd applications/agent_as_a_judge
```

### Install Dependencies

```bash
# Core dependencies
pip install -e .

# Or install with all optional extras
pip install -e ".[all]"

# Download spacy model (if using trajectory search)
python -m spacy download en_core_web_sm
```

You can also install specific extras as needed:

```bash
pip install -e ".[trajectory]"      # BM25, embedding, fuzzy search
pip install -e ".[code-analysis]"   # AST/graph analysis
pip install -e ".[multimodal]"      # Image, video, PDF support
pip install -e ".[benchmarking]"    # MT-Bench benchmarking pipeline
```

### Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

Example `.env` configuration:

```bash
DEFAULT_LLM="gpt-4o-mini"
OPENAI_API_KEY="sk-your-key"

# Or for local models (Ollama)
DEFAULT_LLM="ollama/llama3.2"
OPENAI_BASE_URL="http://localhost:11434/v1"
```

## Quick Start

### Basic Usage

```python
from pathlib import Path
from camel.camel_as_a_judge import CamelJudgeAgent, JudgeConfig

config = JudgeConfig(setting="gray_box")
judge = CamelJudgeAgent(
    workspace=Path("path/to/code"),
    instance=Path("requirements.json"),
    judge_dir=Path("output"),
    config=config,
    trajectory_file=Path("trajectory.json"),  # Optional
)

results = judge.judge_anything()
print(f"Satisfied: {sum(1 for r in results if r['satisfied'])}/{len(results)}")
```

## Configuration

### JudgeConfig Options

```python
config = JudgeConfig(
    setting="gray_box",                      # "gray_box" or "black_box"
    planning="efficient (no planning)",      # Planning mode
    model_type="gpt-4o-mini",
    temperature=0.0,
    majority_vote=3,                         # Number of judges for voting
    include_dirs=["src", "results"],
    exclude_dirs=["__pycache__", ".git"],
)
```

### Supported Providers

- OpenAI: `gpt-4o-mini`, `gpt-4o`
- Anthropic: `claude-3-5-sonnet-20241022`
- Ollama: `ollama/llama3.2`
- Groq: `groq/llama-3.3-70b-versatile`
- Azure, Together AI, vLLM, LM Studio

## Key APIs

### CamelJudgeAgent

```python
# Core methods
results = judge.judge_anything()                    # Evaluate all requirements
result = judge.check_requirement(criteria, ...)     # Check single requirement
answer = judge.ask_anything("question")             # Ask about workspace

# Analysis
stats = judge.get_workspace_statistics()
cost = judge.get_cost_summary()
```

### JudgeToolkit

```python
# File operations
content = judge.toolkit.read_file(path)
desc, meta = judge.toolkit.read_image(path, task="Describe this plot")
desc, meta = judge.toolkit.read_video(path, task="What happens?")

# Code analysis
tags = judge.toolkit.get_tags()  # Functions, classes, imports
structure = judge.toolkit.get_code_structure()

# Trajectory search (5 strategies)
judge.toolkit.trajectory_accurate_search("error")
judge.toolkit.trajectory_bm25_search("model training", top_n=5)
judge.toolkit.trajectory_embedding_search("optimization", top_n=5)
judge.toolkit.trajectory_fuzzy_search("accurcy", threshold=0.7)
judge.toolkit.trajectory_llm_summary("What went wrong?")
```

## Requirements JSON Format

```json
{
  "name": "evaluation_name",
  "requirements": [
    {"criteria": "Code must have a main() function"},
    {"criteria": "All functions must have docstrings"},
    {"criteria": "Tests must pass with 80%+ coverage"}
  ]
}
```

## Benchmarking (MT-Bench)

The [`benchmarking/`](benchmarking/) directory contains a complete pipeline for evaluating LLMs as judges using [MT-Bench](https://arxiv.org/abs/2306.05685) — comparing CAMEL's agent-based judge against traditional LLM-as-Judge approaches.

### Quick Start

```bash
# 1. Download pre-generated MT-Bench data (30+ model answers)
python benchmarking/scripts/utils/download_mtbench.py

# 2. Run CAMEL agent-based judge
python benchmarking/scripts/generation/gen_judgment_camel_full.py \
    --judge-model openai/gpt-oss:120b \
    --mode single \
    --model-list gpt-4 gpt-3.5-turbo vicuna-7b-v1.3 alpaca-13b

# 3. View results
python benchmarking/scripts/utils/show_result.py --judge-model openai/gpt-oss:120b

# 4. Compare against GPT-4 judge
python benchmarking/scripts/comparison/compare_any_judges.py \
    --judge1 benchmarking/data/mt_bench/model_judgment/gpt-4_single.jsonl \
    --judge2 benchmarking/data/mt_bench/model_judgment/gpt-oss:120b_single_camel_full.jsonl \
    --questions benchmarking/data/mt_bench/question.jsonl \
    --judge1-name "FastChat-GPT4" \
    --judge2-name "CAMEL-gpt-oss-120b"
```

### Available Judges

| Judge | Description |
|-------|-------------|
| **CAMEL Agent** (`gen_judgment_camel_full.py`) | Agent-based evaluation with workspace analysis, evidence collection, and tool usage |
| **FastChat GPT-4** (`gen_judgment.py`) | Standard LLM-as-Judge with prompt templates |
| **Ollama** (`gen_judgment_ollama.py`) | Local open-source model judge via Ollama API |

### Pre-downloaded Models (31 models)

API models: `gpt-4`, `gpt-3.5-turbo`, `claude-v1`, `claude-instant-v1`, `palm-2-chat-bison-001`

Open-source models: `vicuna-7b/13b/33b-v1.3`, `llama-13b`, `alpaca-13b`, `falcon-40b-instruct`, `guanaco-33b/65b`, `mpt-7b/30b-chat`, `wizardlm-13b/30b`, `tulu-30b`, `koala-13b`, `chatglm-6b`, `dolly-v2-12b`, and more.

See [`benchmarking/README.md`](benchmarking/README.md) for the full step-by-step guide, complete model list, and analysis options.

## References

- [CAMEL-AI Documentation](https://docs.camel-ai.org/)
- [Agent-as-a-Judge Paper](https://arxiv.org/abs/2410.10934)
