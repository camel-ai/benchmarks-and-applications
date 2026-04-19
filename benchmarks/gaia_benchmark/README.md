# GAIA Benchmark

OWL (Optimized Workforce Learning) is a hierarchical multi-agent framework for real-world task automation.  To reproduce Workforce inference performance on [GAIA benchmark](https://huggingface.co/datasets/gaia-benchmark/GAIA), follow the steps below:

This use case provides three evaluation scripts to reproduce the experiments in the paper:

| Script | Model | Backend |
|--------|-------|---------|
| `run_gaia_workforce_claude_4_5.py` | Claude-4.5-Sonnet | Anthropic (OpenAI-compatible) |
| `run_gaia_workforce_gpt5.py` | GPT-5 | OpenAI |
| `run_gaia_workforce_gpt5_mini.py` | GPT-5-Mini | OpenAI |

All model backends (including Anthropic) are implemented as OpenAI-compatible format, accessed through a unified API base URL.

For reproduction of earlier results with GPT-4o and Claude-3.7-Sonnet, see the [OWL repository (gaia69 branch)](https://github.com/camel-ai/owl/tree/gaia69).

## Architecture

The framework uses a modified CAMEL 0.2.46 with a hierarchical workforce:

- **Planner**: Decomposes complex tasks into subtasks
- **Coordinator**: Assigns subtasks to specialized workers
- **Workers**: Web Agent, Document Processing Agent, Reasoning/Coding Agent

Document processing uses [MinerU](https://mineru.net) for RAG-based document extraction and retrieval.

## Quick Start

### 1. Clone the Repository (Sparse Checkout)

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set benchmarks/gaia_benchmark
cd benchmarks/gaia_benchmark
```

### 2. Create Conda Environment

```bash
conda create -n owl python=3.11
conda activate owl
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
playwright install
```

### 4. Set Up Environment Variables

Copy the example file and fill in your API keys:

```bash
cp .env_example .env
```

Edit `.env` with the following configuration:

```bash
#===========================================
# MODEL & API
# (See https://docs.camel-ai.org/key_modules/models.html#)
#===========================================

# OpenAI API
OPENAI_API_KEY="your-openai-api-key"
OPENAI_API_BASE_URL="your-openai-compatible-base-url"

# Anthropic API (served via OpenAI-compatible endpoint)
ANTHROPIC_API_KEY="your-anthropic-api-key"
ANTHROPIC_API_BASE_URL="your-anthropic-compatible-base-url"

#===========================================
# Tools & Services API
#===========================================

# Google Search API (https://coda.io/@jon-dallas/google-image-search-pack-example/search-engine-id-and-google-api-key-3)
GOOGLE_API_KEY="your-google-api-key"
SEARCH_ENGINE_ID="your-search-engine-id"

# Firecrawl API (https://www.firecrawl.dev/)
FIRECRAWL_API_KEY="your-firecrawl-api-key"

# MinerU API (https://mineru.net)
MINERU_API_KEY="your-mineru-api-key"
```

### 5. Download the GAIA Dataset

The dataset is automatically downloaded on first run from Hugging Face (pinned to a specific revision). It requires a valid `HF_TOKEN` in your `.env` if the dataset is gated. Alternatively, you can manually download from:

- [GAIA Dataset on Hugging Face](https://huggingface.co/datasets/gaia-benchmark/GAIA/tree/897f2dfbb5c952b5c3c1509e648381f9c7b70316)

### 6. Run Evaluation

```bash
# Claude-4.5-Sonnet
python run_gaia_workforce_claude_4_5.py

# GPT-5
python run_gaia_workforce_gpt5.py

# GPT-5-Mini
python run_gaia_workforce_gpt5_mini.py
```

### Configuration

You can modify the following variables in each run script:

```python
LEVEL = "all"       # Task difficulty: 1, 2, 3, or "all"
on = "valid"        # Dataset split: "valid" or "test"
MAX_TRIES = 1       # Number of retry attempts per task
test_idx = [1]      # Specific task indices, or None for all tasks
```

### Results

Results are saved to `results/workforce/` as JSON files:

```
results/workforce/workforce_{LEVEL}_pass{MAX_TRIES}_{model}.json
```
