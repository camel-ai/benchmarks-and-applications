# Simulating Population Decision Dynamics

> **Note on language:** The original implementation and all benchmark experiments
> were conducted with **Chinese-language prompts** (matching the Weibo dataset language).
> Per repository policy, source files in this repo use English. The original Chinese
> prompt text can be found in the upstream reference implementation:
> <https://github.com/Miracle1207/Mean-Field-LLM>

This is the code for the Simulating Population Decision Dynamics benchmark in the CAMEL framework paper. The benchmark evaluates Mean Field RL style population simulation on Weibo rumor-discussion data.


## Clone Target Repository

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set applications/simulating_population_decision_dynamics
```

## Place Files into CAMEL (for running unchanged scripts)

Place the files into CAMEL paths:

```bash
git clone https://github.com/camel-ai/camel.git
cd camel

# Core source files (copied as-is)
# Copy the minimal CAMEL submodules included in this benchmark into your local camel repo
rsync -a \
    --exclude pyproject.toml \
    --exclude requirements.txt \
    /path/to/benchmarks_and_applications/applications/simulating_population_decision_dynamics/ \
    /path/to/camel/
```

For the new environment `mfllm` (aligned with the pinned dependency set in this benchmark):
# Copy the minimal CAMEL submodules included in this benchmark into your local camel repo
rsync -a \
    --exclude pyproject.toml \
    --exclude requirements.txt \
    /path/to/benchmarks_and_applications/applications/simulating_population_decision_dynamics/ \
    /path/to/camel/
```

For the new environment `mfllm` (aligned with the pinned dependency set in this benchmark):

```bash
conda create -n mfllm python=3.12 -y
conda activate mfllm
# Install CAMEL from the local path, with all extras. This ensures you have the exact versions of dependencies as specified by this benchmark.
pip install -e .
# Install from the benchmark directory.
# requirements.txt installs CAMEL from its local source path and all pinned extras.
cd /path/to/benchmarks_and_applications/applications/simulating_population_decision_dynamics
pip install -r requirements.txt
cd -
```

If needed, copy `.env.example` to `.env` and fill API keys.

## Dataset

This benchmark uses the Mean-Field-LLM Weibo dataset.

- Source repository: https://github.com/Miracle1207/Mean-Field-LLM
- Data path in that repository: `mf_llm/data/rumdect`
- Local structure details: [data/README.md](data/README.md)

Example setup:

```bash
git clone https://github.com/Miracle1207/Mean-Field-LLM.git
cp -r /path/to/Mean-Field-LLM/mf_llm/data/rumdect /path/to/camel/data/
cp -r /path/to/Mean-Field-LLM/mf_llm/data/rumdect /path/to/camel/data/
```

## Usage

For local model inference, you can use the following command:
For local model inference, you can use the following command:
```bash
vllm serve <model_path> \
    --served-model-name gpt-3.5-turbo \
    --api-key vllm \
    --port 8000 \
    --enforce-eager
```

vllm serve <model_path> \
    --served-model-name gpt-3.5-turbo \
    --api-key vllm \
    --port 8000 \
    --enforce-eager
```


Main benchmark:

```bash
python examples/mean_field/batch_weibo_runner.py   --file_names 4264473811,5484516113,6143639461,7577781753,7689288299,8209825805,8514365559,8535326047,8807689996,9131655687   --algs mf,hot,pre   --comment_n 15   --batch_size 10   --simulation_start 0   --model gpt-3.5-turbo   --api_key vllm   --base_url http://localhost:8000/v1
python examples/mean_field/batch_weibo_runner.py   --file_names 4264473811,5484516113,6143639461,7577781753,7689288299,8209825805,8514365559,8535326047,8807689996,9131655687   --algs mf,hot,pre   --comment_n 15   --batch_size 10   --simulation_start 0   --model gpt-3.5-turbo   --api_key vllm   --base_url http://localhost:8000/v1
```

Evaluation:

```bash
python examples/mean_field/combined_metrics_eval.py --eval_dir <eval_dir>
python examples/mean_field/combined_metrics_eval.py --eval_dir <eval_dir>
```
