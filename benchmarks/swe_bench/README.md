# SWE-Bench

Code for the SWE-Bench evaluation section in the CAMEL framework paper.
This integration connects CAMEL's agent infrastructure to the
[SWE-bench](https://www.swebench.com/) software engineering benchmark,
supporting both text-based inference and interactive tool-driven debugging
within Docker containers.

SWE-bench is described in
[Jimenez et al., 2024](https://arxiv.org/abs/2310.06770).
Our integration replaces the original model invocation stack with CAMEL's
`ChatAgent` and `ModelFactory`, while remaining fully compatible with the
official evaluation harness.

## File Structure

| File | Description |
|---|---|
| `run_swebench.py` | CLI entry point with `inference`, `inference_tools`, and `evaluate` sub-commands |
| `swebench_benchmark.py` | Core benchmark class (`SWEbenchBenchmark`) for text-based inference mode |
| `pyproject.toml` | Dependency specification |
| `.env.example` | Template for required environment variables |

## Prerequisites

- **Docker** – required for the tool-driven inference mode and evaluation.
  Ensure the Docker daemon is running before launching experiments.
- **Python 3.10+**

## Installation

Clone only this benchmark folder via sparse checkout:

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set benchmarks/swe_bench
cd benchmarks/swe_bench
```

Install dependencies:

```bash
pip install camel-ai[all]
pip install "swebench>=2.1.0" docker tqdm
```

## Configuration

Copy `.env.example` to `.env` and set the required variables:

```bash
cp .env.example .env
```

Load the environment variables before running:

```bash
set -a && source .env && set +a
```

## Usage

The entry script `run_swebench.py` provides three sub-commands.

### 1. Text-based Inference (`inference`)

Produces prediction JSONL files compatible with the official SWE-bench
harness using a single-turn `ChatAgent`:

```bash
python run_swebench.py inference \
    --dataset_name_or_path princeton-nlp/SWE-bench_oracle \
    --split test \
    --output_dir ./outputs \
    --data_cache .cache \
    --model_name gpt-4o \
    --run_id my_run
```

### 2. Tool-driven Inference (`inference_tools`)

Runs an interactive agent loop inside the official Docker harness –
the agent can inspect the repository, apply patches, and run tests
iteratively:

```bash
python run_swebench.py inference_tools \
    --dataset_name_or_path princeton-nlp/SWE-bench_Verified \
    --split test \
    --output_dir ./outputs \
    --model_name gpt-4o \
    --run_id my_tools_run \
    --max_rounds 6 \
    --test_timeout 900 \
    --num_workers 4
```

### 3. Evaluation (`evaluate`)

Runs the official SWE-bench evaluation on a prediction file:

```bash
python run_swebench.py evaluate \
    --dataset_name princeton-nlp/SWE-bench_Verified \
    --split test \
    --predictions_path ./outputs/gpt-4o__SWE-bench_Verified__test.jsonl \
    --max_workers 16 \
    --report_dir ./reports \
    --run_id my_eval_run
```

Run `python run_swebench.py <command> --help` for the full argument list
of each sub-command.

## Datasets

Both datasets are automatically downloaded via Hugging Face `datasets`:

- [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) –
  curated subset with human-validated patches.
- [SWE-bench Oracle](https://huggingface.co/datasets/princeton-nlp/SWE-bench_oracle) –
  dataset with oracle retrieval context.
