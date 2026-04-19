# PopQA Benchmark

Agentic RAG pipeline for the [PopQA](https://huggingface.co/datasets/akariasai/PopQA) long-tail entity QA benchmark, built with CAMEL's `Workforce` (PIPELINE mode) and `ChatAgent`.

The pipeline uses **vLLM** for local inference and orchestrates five specialized agents through a six-stage pipeline:

1. **Query Expansion** – A query analyst agent rewrites the original question into multiple search queries.
2. **Retrieval + RRF Fusion** – A retriever agent fetches passages and fuses results via Reciprocal Rank Fusion (RRF) with lightweight lexical reranking.
3. **Answer Generation** – An answer writer agent produces a short answer grounded in the retrieved passages.
4. **Evidence-Based Verification** – An evidence judge agent checks whether the answer is directly supported by the passages.
5. **Retry** (optional) – If verification fails, the pipeline re-expands queries, re-retrieves, and re-generates.
6. **Fallback** – If no supported answer is found after retry, a fallback writer agent answers from parametric knowledge.

Evaluation uses SQuAD-style **Exact Match (EM)**.

## Installation

Clone only this benchmark (sparse checkout):

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set benchmarks/popqa_benchmark
```

Install dependencies:

```bash
cd benchmarks/popqa_benchmark
pip install -e .
```

## Prerequisites

1. **A retrieval server** running at `http://127.0.0.1:8000/retrieve` that accepts JSON POST requests with batch queries and returns passages from a Wikipedia-style corpus.
2. **A local model** supported by vLLM (e.g., `Qwen2.5-7B-Instruct` or `Qwen3-8B`).

## Dataset

This benchmark uses the [PopQA](https://huggingface.co/datasets/akariasai/PopQA) dataset (`akariasai/PopQA`, test split, 14,267 samples). It is downloaded automatically at runtime via Hugging Face `datasets`.

## Usage

### Qwen2.5-7B-Instruct

```bash
python -m popqa_benchmark.main \
  --model_path /path/to/Qwen2.5-7B-Instruct \
  --retrieval_url http://127.0.0.1:8000/retrieve \
  --batch_size 128 \
  --num_queries 5 \
  --retr_topk_per_query 20 \
  --ctx_topk 6 \
  --max_new_tokens 512 \
  --enable_retry \
  --max_samples 0
```

### Qwen3-8B

```bash
python -m popqa_benchmark.main \
  --model_path /path/to/Qwen3-8B \
  --retrieval_url http://127.0.0.1:8000/retrieve \
  --batch_size 128 \
  --num_queries 5 \
  --retr_topk_per_query 20 \
  --ctx_topk 6 \
  --max_new_tokens 512 \
  --enable_retry \
  --max_samples 0
```

Set `--max_samples 100` for a quick test run, or `0` (default) to evaluate the full dataset.

### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--model_path` | *(required)* | Path to local model for vLLM |
| `--retrieval_url` | `http://127.0.0.1:8000/retrieve` | Retrieval server endpoint |
| `--batch_size` | 32 | Number of samples per batch |
| `--num_queries` | 3 | Number of expanded search queries |
| `--retr_topk_per_query` | 5 | Passages retrieved per query |
| `--ctx_topk` | 8 | Top passages fed to the answer agent |
| `--max_new_tokens` | 512 | Max generation tokens for answer/fallback |
| `--enable_retry` | off | Enable judge → retry loop |
| `--max_samples` | 0 (all) | Limit dataset size (0 = full) |
| `--gpu_memory_utilization` | 0.5 | vLLM GPU memory fraction |
| `--out` | `popqa_agentic_rag_preds_fallback.jsonl` | Output predictions file |

## Project Structure

```
popqa_benchmark/
├── pyproject.toml
├── README.md
└── src/popqa_benchmark/
    ├── __init__.py        # Sets dummy OPENAI_API_KEY for CAMEL init
    ├── main.py            # Orchestrator, vLLM inference, CLI entry point
    ├── prompts.py         # System prompts, XML/JSON parsers, prompt builders
    ├── clients.py         # Retrieval server HTTP client
    ├── fusion.py          # RRF fusion and lexical reranking
    └── utils.py           # Normalization and EM evaluation
```

## Results

| Backbone | EM |
|---|---|
| Qwen2.5-7B-Instruct | 0.403 |
| Qwen3-8B | 0.438 |
