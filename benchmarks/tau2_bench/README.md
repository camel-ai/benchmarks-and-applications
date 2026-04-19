# τ²-Bench

This is the code for the τ²-bench (TAU2-Bench) benchmark evaluation in the CAMEL framework paper.

τ²-bench is a multi-turn agentic benchmark that evaluates LLM agents as customer support representatives across three domains: **airline**, **retail**, and **telecom**. Each task involves a simulated user, a domain environment with tools (e.g., flight lookup, order management), and an evaluation system that measures whether the agent correctly follows domain policies.

Reference: [τ²-bench: Benchmarking Table-to-Text Generation](https://github.com/sierra-research/tau2-bench)

## Installation

### Clone only this benchmark (recommended)

```bash
git clone --filter=blob:none --no-checkout https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout init --cone
git sparse-checkout set benchmarks/tau2_bench
git checkout main
```

### Install dependencies

```bash
cd benchmarks/tau2_bench
pip install -e .
```

### Set up environment variables

```bash
cp .env.example .env
# Edit .env and fill in your OpenAI API key
```

## Usage

### Quick smoke test (3 airline tasks)

```bash
python run_tau2_bench.py
```

### Full domain evaluation

```bash
# All airline tasks, 1 trial
python run_tau2_bench.py --domain airline --num-tasks 0 --num-trials 1

# Retail domain with higher concurrency
python run_tau2_bench.py --domain retail --num-tasks 0 --max-concurrency 10

# Use a different agent model
python run_tau2_bench.py --agent-model GPT_4O --user-model GPT_4_1
```

### Command-line arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--domain` | `airline` | Benchmark domain: `airline`, `retail`, `telecom`, or `mock` |
| `--num-tasks` | `3` | Number of tasks to run. `0` = all tasks |
| `--num-trials` | `1` | Number of trials per task |
| `--max-steps` | `60` | Max conversation steps per task |
| `--max-errors` | `5` | Max errors before stopping a task |
| `--max-concurrency` | `5` | Number of parallel workers |
| `--agent-model` | `GPT_4O_MINI` | `ModelType` enum name for the agent |
| `--user-model` | `GPT_4_1_MINI` | `ModelType` enum name for the user simulator |
| `--save-to` | `./results` | Directory to save result JSON files |

## Datasets

All task data (policies, tool databases, user scenarios) is vendored in the `data/` directory. No external downloads are required.

The benchmark covers the following domains:

| Domain | Tasks | Description |
| --- | --- | --- |
| airline | 50 | Flight reservations, cancellations, policy inquiries |
| retail | 50 | Order management, returns, product inquiries |
| telecom | 50 | Account management, tech support, billing |
| mock | 5 | Minimal domain for testing |

## Expected Results

Validated results (single trial, all tasks):

| Domain | Agent / User | Concurrency | Pass@1 | Notes |
| --- | --- | --- | --- | --- |
| airline | GPT-4o / GPT-4.1 | 10 | 0.46 | Close to official 0.42 |
| retail | GPT-4o / GPT-4.1 | 10 | 0.69 | Matches leaderboard ~0.70 |
| airline | GPT-5 / GPT-4.1 | 5 | 0.62 | Reasoning model, ~50 min |

Results are saved as JSON files under the `results/` directory.
