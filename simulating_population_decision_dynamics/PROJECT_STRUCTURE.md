# Project Structure Summary

This document provides an overview of the `simulating_population_decision_dynamics` benchmark project.

## Full Directory Tree

```
simulating_population_decision_dynamics/
│
├── 📄 README.md                           # Main documentation (comprehensive)
├── 📄 QUICKSTART.md                       # 5-minute quick start guide
├── 📄 pyproject.toml                      # Project metadata & dependencies
├── 📄 requirements.txt                    # Pip dependencies
├── 📄 .env.example                        # Environment variables template
│
├── 📁 src/                                # Source code
│   ├── 📄 README.md                       # Import/setup instructions
│   ├── 📁 mean_field/                     # Core Mean Field RL module
│   │   ├── __init__.py                    # Main exports
│   │   ├── types.py                       # Type definitions
│   │   ├── prompts.py                     # Prompt templates
│   │   ├── rollout.py                     # Rollout procedure
│   │   ├── evaluate.py                    # Evaluation metrics
│   │   ├── utils.py                       # Utility functions
│   │   └── TODO.md                        # Development roadmap
│   ├── 📁 environments/                   # Environment implementations
│   │   └── weibo_mean_field_env.py        # Weibo simulation
│   ├── token_counter.py                   # Token counting utilities
│   └── 📁 factories/                      # Agent factories
│       └── weibo_factories.py             # Weibo-specific factories
│
├── 📁 examples/                           # Example scripts
│   ├── README.md                          # Usage guide for all scripts
│   ├── batch_weibo_runner.py              # Main benchmark runner
│   ├── weibo_mf_runner.py                 # Single-topic runner
│   ├── kl_divergence_eval.py              # KL divergence analysis
│   ├── kl_divergence_sweep.py             # Hyperparameter sweep
│   ├── combined_metrics_eval.py           # Multi-metric evaluation
│   └── manual_llm_hallucination.py        # Hallucination testing
│
├── 📁 scripts/                            # Utility scripts
│   └── download_data.py                   # Dataset download script
│
├── 📁 data/                               # Data directory
│   ├── README.md                          # Data setup instructions
│   └── [weibo-rumdect/]                   # Downloaded dataset (external)
│
└── 📁 results/                            # Output directory (auto-created)
    └── [benchmark outputs]                # CSV files, metrics, etc.

```

## File Statistics

### Documentation (4 files, ~7 KB)
| File | Size | Purpose |
|------|------|---------|
| README.md | ~15 KB | Comprehensive guide |
| QUICKSTART.md | ~5 KB | 5-minute intro |
| src/README.md | ~3 KB | Code setup |
| examples/README.md | ~8 KB | Script usage |

### Configuration (4 files, ~2 KB)
| File | Size | Purpose |
|------|------|---------|
| pyproject.toml | ~1.5 KB | Project metadata |
| requirements.txt | ~0.5 KB | Dependencies |
| .env.example | ~0.3 KB | Environment template |
| .gitignore | ~0.2 KB | Git ignore rules |

### Source Code (~2 KB estimat*)
| Directory | Files | Purpose |
|-----------|-------|---------|
| src/mean_field/ | 7 files | Core RL implementation |
| src/environments/ | 1 file | Simulation environment |
| src/factories/ | 1 file | Agent creation |
| token_counter.py | 1 file | Token utilities |

**Note**: Actual code should be copied/linked from main CAMEL repository

### Examples (~10 KB)
| File | Lines | Purpose |
|------|-------|---------|
| batch_weibo_runner.py | ~123 | Main benchmark |
| weibo_mf_runner.py | ~72 | Single topic |
| combined_metrics_eval.py | ~300 | Multi-metric eval |
| kl_divergence_sweep.py | ~191 | Parameter sweep |
| kl_divergence_eval.py | ~145 | KL analysis |
| manual_llm_hallucination.py | ~116 | Hallucination test |

### Scripts (~3 KB)
| File | Purpose |
|------|---------|
| scripts/download_data.py | Download Weibo dataset from HF |

---

## Total Size Breakdown

```
Documentation:      ~33 KB
Configuration:      ~3 KB
Source Code:        ~2 KB (refs to main repo)
Examples:          ~10 KB
Scripts:            ~3 KB
───────────────────────────
Total (without data): ~51 KB ✓ Well under 10 MB limit

Data (external):   ~250 MB 📊 On Hugging Face Hub
```

**Status**: ✅ Complies with repository guidelines (< 10 MB)

---

## Setup Checklist

- [ ] Clone repository
- [ ] Install dependencies: `pip install -e .`
- [ ] Configure `.env` with API key
- [ ] Download data: `python scripts/download_data.py`
- [ ] Run test: `python examples/weibo_mf_runner.py`

---

## Integration with Main CAMEL Repository

### Modules Used from CAMEL

This benchmark depends on:

```python
camel.rl.mean_field           # Core RL implementation
camel.environments            # Environment base classes
camel.agents                  # Agent implementations
camel.models                  # LLM model interfaces
camel.prompts.rl              # Prompt templates
```

### How to Integrate

**In CAMEL repository**:
```bash
benchmarks_and_applications/
└── simulating_population_decision_dynamics/
    ├── README.md              # This benchmark
    ├── pyproject.toml         # Dependencies
    ├── src/                   # Local code refs
    ├── examples/              # Scripts
    └── data/                  # External links
```

---

## Important Notes

### Size Compliance

✅ **Total repository size**: ~50 KB (source + docs)
✅ **Configuration requirement**: < 10 MB
✅ **Data location**: External (Hugging Face)

### Code Organization

- **Core code** from main CAMEL repo (shared, not duplicated)
- **Examples** provide runnable scripts
- **Documentation** explains usage and integration
- **Scripts** automate data setup

### Maintenance

- Keep source code in sync with main CAMEL repo
- Update documentation when API changes
- Add tests for new examples
- Monitor code quality with pre-commit hooks

---

## Quick Links

- **Main README**: [README.md](README.md)
- **Quick Start**: [QUICKSTART.md](QUICKSTART.md)
- **Examples Guide**: [examples/README.md](examples/README.md)
- **Source Setup**: [src/README.md](src/README.md)
- **Data Info**: [data/README.md](data/README.md)

---

*Last updated: 2026-03-24*
