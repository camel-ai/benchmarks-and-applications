# Example Scripts

This directory contains ready-to-run scripts for the Mean Field RL benchmark.

## Overview

| Script | Purpose | Runtime | Output |
|--------|---------|---------|--------|
| `batch_weibo_runner.py` | Main benchmark | 5-30 min | CSV metrics |
| `weibo_mf_runner.py` | Single topic | 1-5 min | JSON comments |
| `kl_divergence_eval.py` | Statistical eval | 2-5 min | JSON metrics |
| `kl_divergence_sweep.py` | Hyperparameter search | 30+ min | Plots & tables |
| `combined_metrics_eval.py` | Multi-metric analysis | 5-10 min | CSV reports |
| `manual_llm_hallucination.py` | Hallucination testing | 2-3 min | Analysis |

## Detailed Usage

### 1. batch_weibo_runner.py

**Purpose**: Run comprehensive benchmark comparing multiple algorithms

**Basic Usage**:
```bash
python examples/batch_weibo_runner.py \
    --file_names retirement,bank \
    --algs mf,hot,pre
```

**All Parameters**:
```
--file_names STR          Topic IDs (comma-separated)
--algs STR                Algorithms: mf,hot,pre,mf_w_key,mf_w_inter
--model STR               LLM model (default: gpt-4o-mini)
--comment_n INT           Max comments per topic (default: 30)
--batch_size INT          Batch size (default: 10)
--simulation_start INT    Teacher forcing horizon (default: 10)
--output_dir PATH         Results directory (default: ./results/)
--seed INT                Random seed
--num_workers INT         Parallel processes
```

**Example - Full Benchmark**:
```bash
python examples/batch_weibo_runner.py \
    --file_names retirement,bank,energy \
    --algs mf,hot,pre,mf_w_inter \
    --comment_n 30 \
    --batch_size 10 \
    --simulation_start 10 \
    --output_dir ./full_benchmark/
```

**Output Structure**:
```
results/
├── mf/
│   ├── retirement_comments_generated.json
│   ├── retirement_labels.json
│   ├── bank_comments_generated.json
│   └── metrics.json (kl, dtw, f1, etc.)
├── hot/
│   └── ...
└── pre/
    └── ...
```

---

### 2. weibo_mf_runner.py

**Purpose**: Quick single-topic simulation (good for testing/prototyping)

**Basic Usage**:
```bash
python examples/weibo_mf_runner.py --topic retirement
```

**All Parameters**:
```
--topic STR               Topic ID (required)
--model STR               LLM model (default: gpt-4o-mini)
--comment_n INT           Max comments (default: 30)
--batch_size INT          Batch size (default: 10)
--output_file PATH        Output JSON file
--verbose                 Verbose logging
```

**Example - Fast Prototype**:
```bash
python examples/weibo_mf_runner.py \
    --topic retirement \
    --comment_n 10 \
    --batch_size 5 \
    --output_file /tmp/quick_test.json
```

---

### 3. kl_divergence_eval.py

**Purpose**: Statistical divergence analysis

**Basic Usage**:
```bash
python examples/kl_divergence_eval.py \
    --results_dir ./results/
```

**All Parameters**:
```
--results_dir PATH        Results from batch runner
--algorithms STR          Algorithms to compare (comma-separated)
--output_file PATH        Output JSON
--plot                    Generate plots
```

**Example - Comparative Analysis**:
```bash
python examples/kl_divergence_eval.py \
    --results_dir ./results/ \
    --algorithms mf,hot,pre \
    --plot \
    --output_file kl_analysis.json
```

---

### 4. kl_divergence_sweep.py

**Purpose**: Hyperparameter sensitivity analysis

**Basic Usage**:
```bash
python examples/kl_divergence_sweep.py \
    --sweep_params batch_size,simulation_start \
    --ranges 5-20,5-15
```

**All Parameters**:
```
--sweep_params STR        Parameters to sweep (comma-separated)
--ranges STR              Value ranges (e.g., 5-20)
--step INT                Step size (default: 2)
--seeds INT               Random seeds (default: 3)
--output_dir PATH         Output directory (default: ./sweep_results/)
```

**Example - Sensitivity Analysis**:
```bash
python examples/kl_divergence_sweep.py \
    --sweep_params batch_size,simulation_start,comment_n \
    --ranges 5-15,2-20,20-50 \
    --step 3 \
    --output_dir ./sensitivity_analysis/
```

**Output**:
```
sweep_results/
├── sweep_matrix.csv       # Parameter combinations & metrics
├── kl_divergence.png      # Heatmap visualization
├── performance_curves.png # Line plots
└── summary.json           # Statistical summary
```

---

### 5. combined_metrics_eval.py

**Purpose**: Comprehensive multi-metric evaluation

**Basic Usage**:
```bash
python examples/combined_metrics_eval.py \
    --results_dir ./results/
```

**All Parameters**:
```
--results_dir PATH        Results directory
--metrics STR             Metrics: kl,dtw,wasserstein,f1,nll
--output_csv PATH         Output CSV file
--per_comment             Generate per-comment details
--aggregate               Generate aggregate statistics
```

**Example - Full Evaluation**:
```bash
python examples/combined_metrics_eval.py \
    --results_dir ./results/ \
    --metrics kl,dtw,wasserstein,f1 \
    --output_csv ./metrics_summary.csv \
    --per_comment \
    --aggregate
```

**Output Files**:
```
├── metrics_summary.csv        # Aggregate metrics
├── metrics_per_comment.csv    # Detailed breakdown
├── metrics_by_topic.csv       # Topic-level summary
└── metrics_by_algorithm.csv   # Algorithm comparison
```

---

### 6. manual_llm_hallucination.py

**Purpose**: Test and analyze LLM hallucination behavior

**Basic Usage**:
```bash
python examples/manual_llm_hallucination.py
```

**All Parameters**:
```
--topic STR               Topic ID (default: test)
--model STR               LLM model
--num_samples INT         Samples to generate (default: 10)
--output_file PATH        Output JSON
```

**Example - Hallucination Analysis**:
```bash
python examples/manual_llm_hallucination.py \
    --topic retirement \
    --num_samples 20 \
    --output_file hallucination_analysis.json
```

---

## Quick Recipes

### Recipe 1: Fast 5-minute Test
```bash
python examples/weibo_mf_runner.py --topic retirement --comment_n 5 --batch_size 5
```

### Recipe 2: Full Benchmark Comparison
```bash
python examples/batch_weibo_runner.py \
    --file_names retirement,bank,energy \
    --algs mf,hot,pre \
    --comment_n 30 \
    --batch_size 10

python examples/combined_metrics_eval.py --results_dir ./results/
```

### Recipe 3: Parameter Optimization
```bash
python examples/kl_divergence_sweep.py \
    --sweep_params batch_size,simulation_start \
    --ranges 5-15,5-15 \
    --output_dir ./tuning/

# Then analyze results in tuning/sweep_matrix.csv
```

### Recipe 4: Production Evaluation
```bash
# Setup
mkdir production_eval
cd production_eval

# Run benchmarks
python ../examples/batch_weibo_runner.py \
    --file_names retirement,bank,energy,politics \
    --algs mf,hot,pre,mf_w_inter \
    --comment_n 50 \
    --batch_size 20

# Comprehensive evaluation
python ../examples/combined_metrics_eval.py \
    --results_dir . \
    --output_csv metrics.csv \
    --per_comment
```

---

## Output Interpretation

### Common Metrics

| Metric | Better | Interpretation |
|--------|--------|-----------------|
| KL Divergence | Lower | Less statistical difference from real data |
| DTW Distance | Lower | Better temporal sequence alignment |
| Macro F1 | Higher | Better balanced accuracy across all classes |
| Micro F1 | Higher | Better overall prediction accuracy |
| Wasserstein | Lower | Better 1D transport distance |

### Example Results

```json
{
  "mf": {
    "kl_divergence": 0.42,
    "dtw_distance": 1.78,
    "macro_f1": 0.61,
    "micro_f1": 0.64,
    "wasserstein": 0.35,
    "num_samples": 30
  }
}
```

**Interpretation**:
- ✓ Good KL divergence (< 0.5)
- ✓ Reasonable DTW (1.5-2.0 is typical)
- ~ Moderate F1 scores (0.6-0.7 is typical for this task)

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'camel'"
```bash
cd ..  # Go to benchmark root
pip install -e .
```

### "FileNotFoundError: data/weibo-rumdect/..."
```bash
python scripts/download_data.py
```

### "OpenAI API Error"
- Check `.env` file has valid OPENAI_API_KEY
- Verify API account has credits
- Try reducing `--comment_n` or `--batch_size`

### Script runs but produces strange results
- Check `--simulation_start` is reasonable
- Ensure `--batch_size` doesn't exceed `--comment_n`
- Verify data is correct: `python -c "import json; json.load(open('data/weibo-rumdect/test/retirement.json'))"`

---

## Next Steps

- See [../README.md](../README.md) for full documentation
- Check [../QUICKSTART.md](../QUICKSTART.md) for quick reference
- Review [../MEANFIELD_RL_UPDATES.md](../MEANFIELD_RL_UPDATES.md) for technical details

---

Happy experimenting! 🚀
