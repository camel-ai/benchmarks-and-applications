# FURINA Bench

FURINA Bench is an open-sourced role-playing benchmark for evaluating how well LLMs sustain character identity, respond within narrative context, and participate in multi-turn dialogue. This folder also includes the supporting benchmark builder and a synthesis pipeline for generating customizable character-scene data.

## Overview

FURINA Bench is organized around three connected parts:

- `FURINA-Bench`: benchmark datasets, evaluation configs, and evaluation scripts.
- `FURINA-Builder`: multi-character simulation pipeline for generating and judging role-playing interactions.
- `Synthesizing`: pipeline for generating new worldviews, characters, scenes, and initial dialogues.

The benchmark focuses on five dialogue dimensions:

- Context Reliance
- Factual Recall
- Reflective Reasoning
- Conversational Ability
- Preference Alignment

## Clone Only This Folder

To fetch only this benchmark from the repository:

```bash
git clone --filter=blob:none --no-checkout https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout init --cone
git sparse-checkout set furina_bench
git checkout main
```

## Installation

```bash
cd furina_bench
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or from the repository root:

```bash
pip install -e ./furina_bench
```

## Environment Variables

Create a `.env` file from the provided example:

```bash
cp .env.example .env
```

The project supports CAMEL-compatible model backends configured through environment variables, including `OpenAI`, `Anthropic`, `Gemini`, `DeepSeek`, and `Qwen`-compatible endpoints.

## Project Structure

```text
furina_bench/
|- src/furina_bench/
|- FURINA-Bench/
|- FURINA-Builder/
|- Synthesizing/
|- pyproject.toml
`- .env.example
```

## Data

Included benchmark datasets:

- `FURINA-Bench/datasets/furinabench_en.json`
- `FURINA-Bench/datasets/furinabench_zh.json`

Included builder inputs:

- `FURINA-Builder/character_scene_pool/en`
- `FURINA-Builder/character_scene_pool/zh`

## Run FURINA-Bench

```bash
cd FURINA-Bench
python rp_evaluation.py \
  --config ./configs/models.yaml \
  --test_model gpt-4o-mini \
  --judge_model gpt-4o \
  --dataset ./datasets/furinabench_en.json \
  --output ./results/gpt-4o-mini-en.json \
  --summary ./results/summary-en.json \
  --concurrency 1
```

Convenience scripts:

```bash
bash ./rp_evaluation_en.sh
bash ./rp_evaluation_zh.sh
```

## Run FURINA-Builder

```bash
cd FURINA-Builder
python rp_simulation.py \
  --input_character_profile ./configs/charactor_config_en.json \
  --output_file ./results/en_builder_eval.json \
  --script_dir_selection en \
  --min_n 10 \
  --dimension ./configs/criteria_config.yaml \
  --test_ratio 0.3 \
  --config ./configs/model_config.json \
  --max_turns 20
```

Convenience scripts:

```bash
bash ./rp_simulation_en.sh
bash ./rp_simulation_zh.sh
```

## Run the Synthesizing Pipeline

```bash
cd Synthesizing
python synthesizing_character_scene_pool_pipeline.py \
  --model gpt-4o \
  --temperature 1.0 \
  --num-characters 3
```

Optional preview UI:

```bash
cd frontend_preview
python app.py
```

Then open `http://localhost:1210`.

## Outputs

- Benchmark evaluation results are written under `FURINA-Bench/results/`.
- Builder evaluation results are written under `FURINA-Builder/results/`.
- Synthesis pipeline outputs are written under the corresponding folders inside `Synthesizing/`.
