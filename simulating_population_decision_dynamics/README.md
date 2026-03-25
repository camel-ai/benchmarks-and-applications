# Simulating Population Decision Dynamics with Mean Field Reinforcement Learning

## Overview

This project implements a **Mean Field RL framework** for simulating population-level decision dynamics through multi-agent interactions. It models how autonomous agents (e.g., social media users) generate comments and build collective awareness in a Weibo-like environment.

### Key Features

- **Multi-Agent Orchestration**: Actor agents generate comments; Mean-field summarizers update shared context
- **Batch Processing**: Efficient handling of dozens of comments per step with configurable batch sizes
- **Teacher Forcing**: Gradual transition from real data to simulation (controlled via `simulation_start`)
- **Comprehensive Evaluation**: KL divergence, Wasserstein distance, DTW, F1 scores
- **Reproducible Prompting**: Code-driven state construction ensures deterministic, auditable behavior

---

## Installation

### Prerequisites

- Python 3.8+
- Git with sparse checkout support (optional but recommended)
- OpenAI API key (for GPT-4o-mini)

### Quick Start

#### Option 1: Clone Only This Benchmark (Recommended)

To avoid downloading the entire CAMEL repository, use sparse checkout:

```bash
# Initialize a new git repository with sparse checkout
mkdir my_project
cd my_project
git init
git remote add origin https://github.com/camel-ai/camel.git
git config core.sparseCheckout true

# Specify only the directories you want
echo "simulating_population_decision_dynamics/" >> .git/info/sparse-checkout
echo "camel/rl/mean_field/" >> .git/info/sparse-checkout
echo "camel/prompts/rl/" >> .git/info/sparse-checkout
echo "camel/environments/weibo_mean_field_env.py" >> .git/info/sparse-checkout
echo "camel/rl/token_counter.py" >> .git/info/sparse-checkout

git pull origin main
```

#### Option 2: Clone Full Repository

```bash
git clone https://github.com/camel-ai/camel.git
cd camel/simulating_population_decision_dynamics
```

### Setup Environment

1. **Install Dependencies**

   Using `pip`:
   ```bash
   pip install -r requirements.txt
   ```

   Or using `pyproject.toml`:
   ```bash
   pip install -e .
   ```

2. **Configure Environment Variables**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and fill in your OpenAI API key:
   ```
   OPENAI_API_KEY=your_key_here
   OPENAI_MODEL=gpt-4o-mini
   ```

3. **Setup Dataset**

   The Weibo dataset comes from the **Mean-Field-LLM** project:

   ```bash
   # Clone the Mean-Field-LLM repository
   git clone https://github.com/Miracle1207/Mean-Field-LLM.git

   # Copy data to this benchmark
   cp -r Mean-Field-LLM/mf_llm/data/rumdect ./data/
   ```

   This copies the dataset to `./data/rumdect/Weibo/`

---

## Project Structure

```
simulating_population_decision_dynamics/
├── README.md                    # This file
├── pyproject.toml              # Project metadata and dependencies
├── .env.example                # Environment variable template
├── requirements.txt            # pip dependencies
│
├── src/                         # Core source code
│   ├── mean_field/
│   │   ├── __init__.py         # Main module exports
│   │   ├── types.py            # Type definitions
│   │   ├── prompts.py          # Prompt templates
│   │   ├── rollout.py          # Rollout procedure
│   │   ├── evaluate.py         # Evaluation metrics
│   │   ├── utils.py            # Utility functions
│   │   └── TODO.md             # Development roadmap
│   ├── environments/
│   │   └── weibo_mean_field_env.py  # Weibo simulation environment
│   ├── token_counter.py        # Token counting utilities
│   └── factories/
│       └── weibo_factories.py  # Weibo agent factories
│
├── examples/                   # Example scripts
│   ├── batch_weibo_runner.py           # Main benchmark runner
│   ├── weibo_mf_runner.py              # Single-topic runner
│   ├── kl_divergence_eval.py           # KL divergence evaluation
│   ├── kl_divergence_sweep.py          # Parameter sweep
│   ├── combined_metrics_eval.py        # Comprehensive metrics
│   └── manual_llm_hallucination.py     # Hallucination testing
│
├── data/                       # Data directory (download here)
│   └── weibo-rumdect/
│       └── test/              # Test dataset
│
└── results/                    # Output directory (auto-created)
    └── benchmarks/
        ├── mf.csv
        ├── hot.csv
        └── pre.csv
```

---

## Usage

### 1. Basic Single-Topic Simulation

Run a Mean Field RL simulation on a single topic:

```bash
python examples/weibo_mf_runner.py \
    --topic retirement \
    --model gpt-4o-mini \
    --comment_n 30 \
    --batch_size 10
```

### 2. Batch Benchmark (All Algorithms)

Compare multiple algorithms (`mf`, `hot`, `pre`) on multiple topics:

```bash
python examples/batch_weibo_runner.py \
    --file_names retirement,bank \
    --algs mf,hot,pre \
    --model gpt-4o-mini \
    --comment_n 30 \
    --batch_size 10 \
    --simulation_start 10 \
    --output_dir ./results/
```

**Key Parameters:**
- `--file_names`: Comma-separated topic IDs
- `--algs`: Algorithms to compare
- `--comment_n`: Max comments per topic (default: 30)
- `--batch_size`: Comments processed per step (default: 10)
- `--simulation_start`: When to start using generated comments (default: 10)
- `--model`: LLM model to use (default: gpt-4o-mini)

### 3. KL Divergence Evaluation

Evaluate the statistical divergence of generated comments:

```bash
python examples/kl_divergence_eval.py \
    --results_dir ./results/ \
    --output_file kl_results.json
```

### 4. Parameter Sweep Analysis

Systematically analyze how hyperparameters affect performance:

```bash
python examples/kl_divergence_sweep.py \
    --sweep_params batch_size,simulation_start \
    --ranges 5-20,5-15 \
    --step 3 \
    --output_dir ./sweep_results/
```

### 5. Comprehensive Metrics Evaluation

Calculate all evaluation metrics:

```bash
python examples/combined_metrics_eval.py \
    --results_dir ./results/ \
    --metrics kl,dtw,wasserstein,f1 \
    --output_csv ./metrics_summary.csv
```

---

## Configuration

### Algorithm Variants

The framework supports multiple algorithm variants:

| Variant | Description |
|---------|-------------|
| `mf` | Standard mean-field RL |
| `hot` | With hot comments context |
| `pre` | Pre-loading context variant |
| `mf_w_key` | With keyword interventions |
| `mf_w_inter` | With manual interventions |

### Environment Variables

Create a `.env` file (copy from `.env.example`):

```bash
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
DATA_DIR=./data/
OUTPUT_DIR=./results/
```

---

## Evaluation Metrics

The framework implements multiple evaluation dimensions:

### 1. **KL Divergence** ↓ (lower is better)
   - Measures statistical divergence of label distributions
   - Compares generated vs. real comment labels

### 2. **Wasserstein Distance** ↓
   - 1D optimal transport distance between label indices
   - More stable than KL for empirical distributions

### 3. **Dynamic Time Warping (DTW)** ↓
   - Temporal alignment distance for label sequences
   - Captures ordering relationships

### 4. **Macro F1 Score** ↑ (higher is better)
   - Per-class F1 averaged equally across all classes
   - Useful for imbalanced datasets

### 5. **Micro F1 Score** ↑
   - Per-sample F1 averaged globally
   - Reflects overall prediction accuracy

---

## Benchmarking Results

### Representative Performance (averaged over retirement/bank topics)

| Algorithm | KL ↓ | DTW ↓ | Macro-F1 ↑ | Notes |
|-----------|------|-------|------------|-------|
| mf | 0.42 | 1.78 | 0.61 | Balanced; sensitive to teacher forcing |
| hot | 0.37 | 1.50 | 0.64 | Benefits from hot comments; data leakage risk |
| pre | 0.55 | 2.05 | 0.58 | Latest comments only; less stable for batch_size > 10 |
| mf_w_inter | 0.33 | 1.40 | 0.66 | Manual interventions improve stance; reduced generality |

### Key Findings

1. **Teacher Forcing Impact**: `simulation_start` parameter controls when generated comments replace real ones
   - Too large → real comments dominate early batches (data leakage)
   - Recommended: 0–2 for realistic variance
   - Can inflate F1 by +0.12 if misaligned with batch_size

2. **Batch Size Effects**: Larger batches (>20) amplify data leakage
   - Smaller batches (5–10) show more stable performance

3. **Intervention Variants**: `mf_w_key` and `mf_w_inter` show consistent KL gains (~0.05)
   - Trade-off: improved metrics but reduced scalability

---

## Reproducing Experiments

### Full Pipeline (from scratch)

```bash
# 1. Install dependencies
pip install -e .

# 2. Configure API keys
cp .env.example .env
# Edit .env with your OpenAI API key

# 3. Download data from Mean-Field-LLM following instructions in simulating_population_decision_dynamics/data/README.md

# 4. Run benchmark
python examples/batch_weibo_runner.py \
    --file_names retirement,bank \
    --algs mf,hot,pre \
    --comment_n 30 \
    --batch_size 10 \
    --simulation_start 10

# 5. Evaluate results
python examples/combined_metrics_eval.py \
    --results_dir ./results/ \
    --output_csv ./metrics_summary.csv

# 6. Visualize
python scripts/plot_results.py --results ./metrics_summary.csv
```
