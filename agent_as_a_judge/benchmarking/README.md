# MT-Bench Benchmarking for CAMEL-as-a-Judge

This directory contains the complete benchmarking pipeline for evaluating LLMs as judges using [MT-Bench](https://arxiv.org/abs/2306.05685), with special focus on comparing CAMEL's agent-based judge against traditional LLM-as-Judge approaches.

## CAMEL-as-a-Judge Architecture

<p align="center">
  <img src="../assets/CAAJ.png" alt="CAMEL Agent-as-a-Judge Architecture" width="800"/>
</p>

The CAMEL judge pipeline flows through four sequential agents — **Planner**, **Locator**, **Evidence Collector**, and **Judge** — each interacting with a shared **Tracker** that coordinates access to the underlying toolkits (File Toolkit, Code Search, Trajectory Search, Graph/AST, Multimodal Toolkit, Text Retrieve). The final output includes the judgment decision along with Cost, Memory, and Statistics tracking.

## Overview

MT-Bench is a multi-turn benchmark with 80 questions across 8 categories (writing, roleplay, reasoning, math, coding, extraction, STEM, humanities). The pipeline has three phases:

```
1. Generate Model Answers  ──>  2. Generate Judgments  ──>  3. Analyze & Compare
   (gen_model_answer.py)          (gen_judgment_*.py)         (analyze/compare scripts)
   (gen_api_answer.py)
```

## Project Structure

```
benchmarking/
├── scripts/
│   ├── generation/              # Answer & judgment generation
│   │   ├── gen_model_answer.py  # Generate answers from local models (HuggingFace)
│   │   ├── gen_api_answer.py    # Generate answers from API models (OpenAI, Anthropic, Ollama)
│   │   ├── gen_judgment.py      # FastChat standard LLM-as-Judge (GPT-4)
│   │   ├── gen_judgment_camel_full.py  # CAMEL agent-based judge
│   │   └── gen_judgment_ollama.py      # Ollama-compatible judge (local models)
│   ├── analysis/                # Judge comparison & analysis
│   │   ├── analyze_judges.py           # Multi-judge comprehensive comparison
│   │   ├── analyze_judges_flexible.py  # Flexible subset comparison
│   │   └── evaluate_against_human.py   # Validate judges vs human judgments
│   ├── comparison/              # Pairwise judge comparison
│   │   ├── compare_judges.py          # CAMEL vs FastChat comparison
│   │   └── compare_any_judges.py      # Flexible two-judge comparison tool
│   └── utils/                   # Utilities
│       ├── download_mtbench.py        # Download pre-generated MT-Bench data
│       ├── show_result.py             # Display rankings & leaderboards
│       ├── qa_browser.py              # Interactive Q&A browser (Gradio)
│       └── run_comparison_benchmark.sh # Automated benchmark pipeline
├── data/
│   ├── judge_prompts.jsonl      # Judge prompt templates
│   └── mt_bench/
│       ├── question.jsonl       # 80 benchmark questions (2 turns each)
│       ├── model_answer/        # Pre-generated model answers (30+ models)
│       ├── reference_answers/   # GPT-4 reference answers for math/reasoning
│       └── model_judgment/      # Judge outputs
├── analysis/                    # Pre-computed analysis results
├── results/                     # Sample benchmark outputs
└── docs/                        # Additional documentation
```

## Prerequisites

```bash
# Core dependencies
pip install "fschat[model_worker,webui]"
pip install anthropic
pip install camel-ai python-dotenv rich

# For CAMEL judge
pip install sentence-transformers rank-bm25 rapidfuzz spacy networkx tree-sitter-languages

# For local model serving (optional)
pip install vllm
```

## Step-by-Step Guide

### Step 1: Download MT-Bench Data

Download pre-generated model answers and reference judgments from Hugging Face:

```bash
python scripts/utils/download_mtbench.py
```
Or you can download the precomputed responses from [https://huggingface.co/datasets/ItsMaxNorm/mt-bench-CAAJ]
This populates `data/mt_bench/model_answer/` with answers from 30+ models and downloads GPT-4 reference judgments.

### Step 2: Generate Model Answers (Optional)

Skip this step if you only want to judge the pre-downloaded models.

**For local models (via HuggingFace/FastChat):**

```bash
python scripts/generation/gen_model_answer.py \
    --model-path lmsys/vicuna-7b-v1.5 \
    --model-id vicuna-7b-v1.5
```

**For API-based models (OpenAI, Anthropic, Ollama):**

```bash
# Via OpenAI-compatible API
python scripts/generation/gen_api_answer.py \
    --model gpt-4 \
    --parallel 50

# Via vLLM server
vllm serve openai/gpt-oss-20b --dtype auto
OPENAI_API_KEY="dummy" python scripts/generation/gen_api_answer.py \
    --model openai/gpt-oss-20b \
    --openai-api-base http://localhost:11434/v1 \
    --parallel 50
```

Answers are saved to `data/mt_bench/model_answer/{model_id}.jsonl`.

### Step 3: Generate Judgments

Three judge backends are available. Each supports three evaluation modes:
- **`single`** - Score each answer on a 1-10 scale
- **`pairwise-baseline`** - Compare each model against a baseline (e.g., GPT-3.5)
- **`pairwise-all`** - Compare all model pairs

**CAMEL Agent-based Judge (recommended):**

```bash
# Single scoring mode
python scripts/generation/gen_judgment_camel_full.py \
    --judge-model openai/gpt-oss:120b \
    --mode single \
    --model-list alpaca-13b vicuna-7b-v1.3 gpt-3.5-turbo gpt-4

# Pairwise baseline mode
python scripts/generation/gen_judgment_camel_full.py \
    --judge-model openai/gpt-oss:120b \
    --mode pairwise-baseline \
    --baseline-model gpt-3.5-turbo \
    --model-list alpaca-13b vicuna-7b-v1.3 gpt-4
```

**FastChat Standard Judge (GPT-4):**

```bash
python scripts/generation/gen_judgment.py \
    --judge-model gpt-4 \
    --mode single \
    --model-list alpaca-13b vicuna-7b-v1.3 gpt-3.5-turbo gpt-4
```

**Ollama Local Judge:**

```bash
python scripts/generation/gen_judgment_ollama.py \
    --judge-model ollama/gpt-oss:20b \
    --mode single \
    --model-list alpaca-13b vicuna-7b-v1.3
```

Judgments are saved to `data/mt_bench/model_judgment/{judge_model}_{mode}.jsonl`.

### Step 4: View Results & Rankings

```bash
# Show model rankings (single mode)
python scripts/utils/show_result.py --judge-model openai/gpt-oss:120b

# Show pairwise win rates
python scripts/utils/show_result.py --judge-model gpt-4 --mode pairwise-all

# Save results to file
python scripts/utils/show_result.py --judge-model openai/gpt-oss:120b > results/my_results.txt
```

### Step 5: Compare Judges

**Compare any two judges:**

```bash
python scripts/comparison/compare_any_judges.py \
    --judge1 data/mt_bench/model_judgment/gpt-4_single.jsonl \
    --judge2 data/mt_bench/model_judgment/gpt-oss:120b_single_camel_full.jsonl \
    --questions data/mt_bench/question.jsonl \
    --judge1-name "FastChat-GPT4" \
    --judge2-name "CAMEL-gpt-oss-120b"
```

**Multi-judge comprehensive analysis:**

```bash
python scripts/analysis/analyze_judges.py
```

This produces 8 comparison tables: overall statistics, Pearson correlation, agreement rates, category-wise scores, score distributions, biggest disagreements, CAMEL satisfaction rates, and mean absolute differences.

**Validate against human judgments:**

```bash
python scripts/analysis/evaluate_against_human.py
```

Computes Cohen's Kappa and agreement rates against the `lmsys/mt_bench_human_judgments` dataset.

### Step 6: Browse Results Interactively (Optional)

```bash
python scripts/utils/qa_browser.py
```

Launches a Gradio UI for browsing questions, model answers, and judge evaluations.

## Available Models

### Pre-downloaded Model Answers

The following 31 models have pre-generated answers available via `download_mtbench.py`:

| Model | Size | Type |
|-------|------|------|
| `gpt-4` | - | API (OpenAI) |
| `gpt-3.5-turbo` | - | API (OpenAI) |
| `claude-v1` | - | API (Anthropic) |
| `claude-instant-v1` | - | API (Anthropic) |
| `palm-2-chat-bison-001` | - | API (Google) |
| `vicuna-7b-v1.3` | 7B | Open-source |
| `vicuna-13b-v1.3` | 13B | Open-source |
| `vicuna-33b-v1.3` | 33B | Open-source |
| `llama-13b` | 13B | Open-source (Meta) |
| `alpaca-13b` | 13B | Open-source (Stanford) |
| `koala-13b` | 13B | Open-source |
| `guanaco-33b` | 33B | Open-source |
| `guanaco-65b` | 65B | Open-source |
| `falcon-40b-instruct` | 40B | Open-source (TII) |
| `mpt-7b-chat` | 7B | Open-source (MosaicML) |
| `mpt-30b-chat` | 30B | Open-source (MosaicML) |
| `mpt-30b-instruct` | 30B | Open-source (MosaicML) |
| `wizardlm-13b` | 13B | Open-source |
| `wizardlm-30b` | 30B | Open-source |
| `tulu-30b` | 30B | Open-source |
| `nous-hermes-13b` | 13B | Open-source |
| `chatglm-6b` | 6B | Open-source (Tsinghua) |
| `dolly-v2-12b` | 12B | Open-source (Databricks) |
| `fastchat-t5-3b` | 3B | Open-source |
| `baize-v2-13b` | 13B | Open-source |
| `gpt4all-13b-snoozy` | 13B | Open-source |
| `h2ogpt-oasst-open-llama-13b` | 13B | Open-source (H2O) |
| `oasst-sft-4-pythia-12b` | 12B | Open-source |
| `oasst-sft-7-llama-30b` | 30B | Open-source |
| `rwkv-4-raven-14b` | 14B | Open-source (RWKV) |
| `stablelm-tuned-alpha-7b` | 7B | Open-source (Stability AI) |

### Ollama Models

| Model | Description |
|-------|-------------|
| `gpt-oss-20b` | Open-source model served via Ollama |

### Available Judge Outputs

| Judge File | Judge Model | Mode | Type |
|------------|-------------|------|------|
| `gpt-4_single.jsonl` | GPT-4 | Single | FastChat |
| `gpt-4_pair.jsonl` | GPT-4 | Pairwise | FastChat |
| `gpt-oss:120b_single_camel_full.jsonl` | GPT-OSS 120B | Single | CAMEL |
| `gpt-oss:20b_single_camel_full_sat.jsonl` | GPT-OSS 20B | Single | CAMEL (with satisfaction) |
| `ollama/gpt-oss:20b_single.jsonl` | GPT-OSS 20B | Single | Ollama |
| `openai/gpt-oss:120b_single_camel_full.jsonl` | GPT-OSS 120B | Single | CAMEL (OpenAI API) |
| `openai/gpt-oss:120b_pair_camel_full.jsonl` | GPT-OSS 120B | Pairwise | CAMEL (OpenAI API) |

## Full Model List for Judgment Commands

To run judgments across all pre-downloaded models:

```bash
--model-list alpaca-13b baize-v2-13b chatglm-6b claude-instant-v1 claude-v1 \
    dolly-v2-12b falcon-40b-instruct fastchat-t5-3b gpt-3.5-turbo gpt-4 \
    gpt4all-13b-snoozy guanaco-33b guanaco-65b h2ogpt-oasst-open-llama-13b \
    koala-13b llama-13b mpt-30b-chat mpt-30b-instruct mpt-7b-chat \
    nous-hermes-13b oasst-sft-4-pythia-12b oasst-sft-7-llama-30b \
    palm-2-chat-bison-001 rwkv-4-raven-14b stablelm-tuned-alpha-7b tulu-30b \
    vicuna-13b-v1.3 vicuna-33b-v1.3 vicuna-7b-v1.3 wizardlm-13b wizardlm-30b
```

## Judge Types Comparison

| Judge | Script | Key Feature |
|-------|--------|-------------|
| **FastChat (GPT-4)** | `gen_judgment.py` | Standard LLM-as-Judge with prompt templates |
| **CAMEL Agent** | `gen_judgment_camel_full.py` | Agent-based evaluation with workspace analysis, evidence collection, and tool usage |
| **Ollama** | `gen_judgment_ollama.py` | Local open-source model judge via Ollama API |

## Supported Model Providers

| Provider | Example Models | Script |
|----------|---------------|--------|
| **OpenAI** | `gpt-4`, `gpt-3.5-turbo` | `gen_api_answer.py`, `gen_judgment.py` |
| **Anthropic** | `claude-v1`, `claude-instant-v1` | `gen_api_answer.py` |
| **Google** | `palm-2-chat-bison-001` | `gen_api_answer.py` |
| **Ollama** | Any locally-hosted model | `gen_judgment_ollama.py`, `gen_api_answer.py` |
| **vLLM** | Any HuggingFace model | `gen_api_answer.py` |
| **FastChat** | HuggingFace models with chat templates | `gen_model_answer.py` |
