# Simulating Population Decision Dynamics

This is the code for the Simulating Population Decision Dynamics benchmark in the CAMEL framework paper. The benchmark evaluates Mean Field RL style population simulation on Weibo rumor-discussion data.


## Clone Target Repository

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set simulating_population_decision_dynamics
```

## Place Files into CAMEL (for running unchanged scripts)

Place the files into CAMEL paths:

```bash
git clone https://github.com/camel-ai/camel.git
cd camel

# Core source files (copied as-is)
cp -r /path/to/simulating_population_decision_dynamics/src/mean_field camel/rl/
cp /path/to/simulating_population_decision_dynamics/src/environments/weibo_mean_field_env.py camel/environments/
cp /path/to/simulating_population_decision_dynamics/src/factories/weibo_factories.py camel/rl/nlrl/

# Example scripts (copied as-is)
cp /path/to/simulating_population_decision_dynamics/examples/batch_weibo_runner.py examples/mean_field/
cp /path/to/simulating_population_decision_dynamics/examples/weibo_mf_runner.py examples/mean_field/
cp /path/to/simulating_population_decision_dynamics/examples/kl_divergence_eval.py examples/mean_field/
cp /path/to/simulating_population_decision_dynamics/examples/kl_divergence_sweep.py examples/mean_field/
cp /path/to/simulating_population_decision_dynamics/examples/combined_metrics_eval.py examples/mean_field/
```

Then install dependencies from CAMEL root:

```bash
uv pip install -e .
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
cp -r Mean-Field-LLM/mf_llm/data/rumdect /path/to/benchmarks_and_applications/simulating_population_decision_dynamics/data/
```

## Usage

From CAMEL root:

```bash
python examples/mean_field/weibo_mf_runner.py --topic retirement --comment_n 5 --batch_size 5
```

Main benchmark:

```bash
python examples/mean_field/batch_weibo_runner.py \
   --file_names retirement,bank \
   --algs mf,hot,pre \
   --comment_n 30 \
   --batch_size 10 \
   --simulation_start 10
```

Evaluation:

```bash
python examples/mean_field/combined_metrics_eval.py --results_dir ./results/
```
