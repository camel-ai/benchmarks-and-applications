# AIME Data Synthesis

AIME-style mathematical problem generation using CAMEL's four-stage data generation pipeline.

## Overview

This use case demonstrates CAMEL's data generation capabilities by creating high-quality AIME (American Invitational Mathematics Examination) style problems through a four-stage pipeline:

- **Stage 1**: Seed problem generation using `ChatAgent` with few-shot prompting
- **Stage 2**: Problem diversification using `SelfInstructPipeline` with context-aware expansion
- **Stage 3**: Solution generation using `CoTDataGenerator` with Monte Carlo Tree Search (MCTS)
- **Stage 4**: Quality improvement using `SelfImprovingCoTPipeline` with Self-Taught Reasoner (STaR)

The pipeline generates problems across five mathematical topics: Number Theory, Algebra, Geometry, Combinatorics, and Probability.

## Installation

### Prerequisites

- Python 3.10 or 3.11
- OpenAI API key (for GPT-4o)

### Setup

1. **Clone the repository** (sparse checkout recommended):

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set applications/aime_data_synthesis
cd applications/aime_data_synthesis
```

2. **Install dependencies**:

```bash
# Using pip
pip install -e .

# Or using poetry (recommended)
poetry install
```

3. **Configure API keys**:

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key
# OPENAI_API_KEY="your-openai-api-key-here"
```

## Quick Start

### Option 1: Interactive Quick Start (Recommended)

```bash
python quickstart.py
```

Choose from:
- **Quick Demo**: Generate 5 problems (~15 minutes, ~$2-3)
- **Full Workflow**: Generate 30 problems (~2-3 hours, ~$20-30)

### Option 2: Manual Step-by-Step

#### Step 1: Generate Problems (Stage 1-4)

```bash
# Generate 30 AIME-style problems
python run_full_pipeline.py --num_problems 30

# Or use predefined modes
python run_full_pipeline.py --mode test    # 2 problems (testing)
python run_full_pipeline.py --mode quick   # 10 problems (default)
python run_full_pipeline.py --mode full    # 30 problems (paper config)
```

**Output**: `output/stage4_improved/improved_problems.json`

#### Step 2: Evaluate Problem Quality (LLM Judge)

```bash
cd evaluation
python llm_judge.py --input ../output/stage4_improved/improved_problems.json
```

**Evaluation Dimensions**:
- Clarity (20%)
- Correctness (25%)
- Difficulty Match (20%)
- Answer Validity (15%)
- Completeness (20%)

**Output**: `evaluation/llm_judge_results.json`

#### Step 3: Generate Quality Comparison Charts

```bash
cd evaluation
python plot_quality_comparison.py
```

**Output**:
- `evaluation/figures/quality_comparison_dimensions.pdf`
- `evaluation/figures/quality_comparison_overall.pdf`

#### Step 4: Evaluate Model Performance (Pass@k)

Test how well different models can solve the generated problems:

```bash
# Evaluate with GPT-4o
python evaluate_pass_at_k.py --model gpt-4o --samples 10

# Evaluate with Qwen models (requires ModelScope API key)
python evaluate_pass_at_k.py --model qwen3-32b --samples 10
python evaluate_pass_at_k.py --model qwq-32b --samples 10
```

**Output**: `{model}_pass_at_k_results.json`

#### Step 5: Generate Pass@k Comparison Charts

```bash
python analyze_four_models_fixed.py
```

**Output**: `imgs/dataGeneration/four_models_pass_at_k.pdf`

## Project Structure

```
aime_data_synthesis/
├── README.md                          # This file
├── pyproject.toml                     # Dependencies
├── .env.example                       # API key template
├── quickstart.py                      # Interactive quick start
├── config.py                          # Configuration
├── run_full_pipeline.py               # Stage 1-4 pipeline
├── evaluate_pass_at_k.py              # Pass@k evaluation
├── analyze_four_models_fixed.py       # Pass@k visualization
├── src/                               # Core implementations
│   ├── problem_generator.py           # Stage 1: ChatAgent
│   ├── diversifier.py                 # Stage 2: SelfInstructPipeline
│   ├── solution_generator.py          # Stage 3: CoTDataGenerator + MCTS
│   └── quality_improver.py            # Stage 4: SelfImprovingCoTPipeline
├── data/                              # Input data
│   ├── aime_few_shot_examples.json    # Few-shot examples
│   ├── aime_2024.json                 # AIME 2024 benchmark
│   ├── aime_2025.json                 # AIME 2025 benchmark
│   └── ground_truth.json              # Generated 30 problems (reference)
├── evaluation/                        # Evaluation tools
│   ├── llm_judge.py                   # LLM quality evaluation
│   └── plot_quality_comparison.py     # Quality visualization
└── output/                            # Generated outputs (auto-created)
    ├── stage1_base_problems/
    ├── stage2_diversified/
    ├── stage3_with_solutions/
    └── stage4_improved/
```

## Troubleshooting

### API Key Issues
```bash
# Verify your API key is set
python -c "import os; from dotenv import load_dotenv; load_dotenv(); print('API Key:', os.getenv('OPENAI_API_KEY')[:10] + '...' if os.getenv('OPENAI_API_KEY') else 'NOT FOUND')"
```

### Missing Dependencies
```bash
# Reinstall all dependencies
pip install -e . --force-reinstall
```

### Import Errors
```bash
# Make sure you're in the correct directory
cd benchmarks_and_applications/applications/aime_data_synthesis

# Verify Python version
python --version  # Should be 3.10 or 3.11
```
