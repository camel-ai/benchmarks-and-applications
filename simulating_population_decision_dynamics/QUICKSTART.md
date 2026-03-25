# Quick Start Guide

Get started with Mean Field RL simulations in 5 minutes!

## Setup (1 min)

```bash
# Clone this benchmark
git clone --sparse https://github.com/camel-ai/camel.git
cd camel/simulating_population_decision_dynamics

# Install dependencies
pip install -e .

# Setup environment
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Setup Data (2 min)

Clone the Mean-Field-LLM repository and copy the data:

```bash
git clone https://github.com/Miracle1207/Mean-Field-LLM.git
cp -r Mean-Field-LLM/mf_llm/data/rumdect ./data/
```

This copies the Weibo dataset to `./data/rumdect/`.

## Run Benchmark (2 min)

```bash
python examples/batch_weibo_runner.py \
    --file_names retirement \
    --algs mf,hot \
    --comment_n 30 \
    --batch_size 10
```

## View Results

```bash
ls -la results/
# Check CSV files with metrics
```

---

## What Just Happened?

1. **Actor LLM**: Generated comments based on topic and user context
2. **Mean-field LLM**: Summarized population sentiment
3. **Evaluator**: Compared generated vs. real labels on:
   - KL divergence
   - Wasserstein distance
   - F1 scores

---

## Next Steps

- Read [README.md](README.md) for detailed documentation
- Explore [examples/](examples/) for more scripts
- Check [configuration](#configuration) section below for advanced options

---

## Configuration

### Most Important Parameters

```bash
python examples/batch_weibo_runner.py \
    --file_names retirement,bank           # Topics to simulate
    --algs mf,hot,pre                      # Algorithms to compare
    --model gpt-4o-mini                    # LLM model
    --comment_n 30                         # Comments per topic
    --batch_size 10                        # Parallel processing
    --simulation_start 10                  # When to use generated comments
    --output_dir ./results/                # Result location
```

### Key Insights

- **`simulation_start`**: Controls "teacher forcing"
  - Too large → data leakage, inflated F1 scores
  - Recommended: 2–5
  
- **`batch_size`**: Affects both speed and accuracy
  - Larger (20+) → faster but less stable
  - Smaller (5–10) → slower but more realistic

- **`model`**: Trade-off between cost and quality
  - `gpt-4o-mini`: Fast, cheap, good enough
  - `gpt-4-turbo`: Higher quality, more expensive

---

## Troubleshooting

### "API Key not found"
```bash
# Set in .env
OPENAI_API_KEY=sk-...
```

### "Cannot find data"
```bash
# Re-run download
python scripts/download_data.py
```

### "Out of context" errors
- Reduce `--batch_size` to 5–8
- Use `gpt-4-turbo` if budget allows

### "Low F1 scores"
- Increase `--simulation_start` to flush real data
- Check if `batch_size` exceeds `simulation_start`

---

## Advanced: Parameter Sweep

Systematically test different configurations:

```bash
python examples/kl_divergence_sweep.py \
    --sweep_params batch_size,simulation_start \
    --ranges 5-20,5-15 \
    --step 3
```

This tests all combinations and generates plots.

---

## Examples by Use Case

### For Researchers: Full Evaluation
```bash
python examples/combined_metrics_eval.py \
    --results_dir ./results/ \
    --metrics kl,dtw,wasserstein,f1 \
    --export_csv
```

### For Engineers: Single Fast Run
```bash
python examples/weibo_mf_runner.py \
    --topic retirement \
    --comment_n 10 \
    --batch_size 5
```

### For Experimentation: Parameter Tuning
```bash
# Try different simulation_start values
for start in 0 2 5 10; do
  python examples/batch_weibo_runner.py \
    --file_names retirement \
    --simulation_start $start \
    --output_dir results/sim_start_$start/
done
```

---

## Understanding the Output

After running batch_weibo_runner.py:

```
results/
├── mf/
│   ├── retirement_comments_generated.json  # Generated comments
│   ├── retirement_comments_real.json       # Real labels for reference
│   └── metrics.json                        # KL, DTW, F1 scores
├── hot/
│   └── ...
└── pre/
    └── ...
```

Key metrics in `metrics.json`:
- `kl_divergence`: Statistical difference (lower is better)
- `macro_f1`: Per-class accuracy (higher is better)
- `dtw_distance`: Temporal alignment (lower is better)

---

## Need Help?

- Check [README.md](README.md) for full documentation
- See [MEANFIELD_RL_UPDATES.md](../MEANFIELD_RL_UPDATES.md) for technical details
- Visit [GitHub Issues](https://github.com/camel-ai/camel/issues)

---

Happy experimenting! 🚀
