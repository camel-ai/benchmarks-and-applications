# FURINA Bench

FURINA Bench is an open-source role-playing benchmark built with CAMEL for evaluating long-horizon character fidelity, narrative grounding, and multi-turn dialogue quality. This project also includes a benchmark builder for constructing judgeable role-playing scenarios and a synthesis pipeline for generating new character-scene assets.

## Overview

FURINA Bench is organized around three connected components:

- `furina-bench`: benchmark datasets, evaluation configs, and evaluation scripts.
- `furina-builder`: multi-character simulation pipeline for generating and judging role-playing interactions.
- `synthesis`: pipeline for generating new worldviews, characters, scenes, and initial dialogues.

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
git sparse-checkout set applications/customizable_role_playing
git checkout main
```

## Installation

```bash
cd applications/customizable_role_playing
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

The project supports CAMEL-compatible model backends configured through environment variables, including `OpenAI`, `Anthropic`, `Gemini`, `DeepSeek`, and `Qwen` compatible endpoints.

## Project Structure

```text
furina_bench/
|- src/furina_bench/
|- furina-bench/
|- furina-builder/
|- synthesis/
|- data_download.py
|- pyproject.toml
`- .env.example
```

## Data Hosting

The large benchmark and builder JSON assets are hosted on Hugging Face to keep the Git repository lightweight:

- Dataset repository: [Tsumugii/FURINA](https://huggingface.co/datasets/Tsumugii/FURINA)

Download all required assets into the default project layout:

```bash
cd furina_bench
python data_download.py
```

Download only one component:

```bash
python data_download.py --component bench
python data_download.py --component builder
```

Download into a different checkout location:

```bash
python data_download.py --target-root /path/to/furina_bench
```

The downloader restores these paths:

- `furina-bench/datasets/`
- `furina-builder/character_scene_pool/`

For the public dataset, a token is not required for download. If you use a gated mirror or want authenticated access, set `HF_TOKEN` before running the script.

## Run furina-bench

Download the benchmark data first, then run:

```bash
cd furina-bench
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

## Run furina-builder

Download the builder scene pool first, then run:

```bash
cd furina-builder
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

## Run the synthesis Pipeline

```bash
cd synthesis
python synthesis_character_scene_pool_pipeline.py \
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

- Benchmark evaluation results are written under `furina-bench/results/`.
- Builder evaluation results are written under `furina-builder/results/`.
- Synthesis pipeline outputs are written under the corresponding folders inside `synthesis/`.
