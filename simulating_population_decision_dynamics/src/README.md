# Source Code Setup Guide

This directory contains symbolic references or instructions for the core Mean Field RL implementation.

## Option 1: Direct Installation (Recommended)

If you have the main CAMEL repository cloned, the code is automatically available:

```bash
pip install -e /path/to/main/camel
```

This installs:
- `camel.rl.mean_field` - Core Mean Field RL module
- `camel.environments.weibo_mean_field_env` - Weibo simulation environment
- `camel.rl.token_counter` - Token counting utilities
- All supporting prompt and factory classes

## Option 2: Copy Core Files

If you want to develop this benchmark independently, copy these files from the main CAMEL repo:

```bash
# From main CAMEL repository root
cp -r camel/rl/mean_field/ simulating_population_decision_dynamics/src/mean_field/
cp camel/environments/weibo_mean_field_env.py simulating_population_decision_dynamics/src/environments/
cp camel/rl/token_counter.py simulating_population_decision_dynamics/src/
cp -r camel/rl/nlrl/weibo_factories.py simulating_population_decision_dynamics/src/factories/
```

## File Structure Reference

### Core Modules (in `src/`)

```
src/
├── mean_field/
│   ├── __init__.py           # Main exports (186 lines)
│   ├── types.py              # Type definitions (46 lines)
│   ├── prompts.py            # Prompt templates (151 lines)
│   ├── rollout.py            # Rollout procedure (126 lines)
│   ├── evaluate.py           # Evaluation metrics (191 lines)
│   ├── utils.py              # Utilities (28 lines)
│   └── TODO.md               # Development roadmap
├── environments/
│   └── weibo_mean_field_env.py  # Weibo environment (211 lines)
├── token_counter.py          # Token counting (62 lines)
└── factories/
    └── weibo_factories.py    # Agent factories (81 lines)
```

### External Dependencies (from main CAMEL)

These are automatically available if you install camel-ai:

```python
from camel.rl.mean_field import *
from camel.environments import WeiboMeanFieldEnv
from camel.rl.token_counter import TokenCounter
from camel.prompts.rl.weibo import *
```

## Import Conventions

### In Examples

```python
# If using installed camel package
from camel.rl.mean_field import (
    MeanFieldRollout,
    MeanFieldEvaluator
)
from camel.environments import WeiboMeanFieldEnv

# Alternative: direct imports (if in same repo)
from src.mean_field import MeanFieldRollout
from src.environments.weibo_mean_field_env import WeiboMeanFieldEnv
```

### In Scripts

```python
import sys
from pathlib import Path

# Add src to path if needed
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from mean_field import MeanFieldRollout
```

## Size Breakdown

| Component | Size | Status |
|-----------|------|--------|
| mean_field/ | ~700 lines | Core implementation |
| weibo_mean_field_env.py | ~211 lines | Environment |
| Examples | ~1,000 lines | Scripts & benchmarks |
| Tests | ~100 lines | Optional |
| Total Code | ~2,000 lines | ✓ Within 10MB limit |
| Data (external) | 250+ MB | 📊 On Hugging Face |

## Version Compatibility

This benchmark is compatible with:
- CAMEL >= 0.1.0
- Python >= 3.8
- All major LLMs (GPT-3.5, GPT-4, Llama, Claude)

## Troubleshooting

### ImportError: No module 'camel.rl.mean_field'

**Solution 1**: Install main CAMEL package
```bash
pip install camel-ai
```

**Solution 2**: Copy files manually and adjust imports
```bash
cp -r /path/to/camel/camel/rl/mean_field src/
# Then update imports in examples/ to use relative paths
```

### Module not found in src/

- Ensure you've copied files as shown in "Option 2"
- Check that src/ directory structure matches the layout above
- Verify Python version is 3.8+

## Development Workflow

If modifying the benchmark:

1. **Keep code organized** in `src/mean_field/`
2. **Test locally** before committing
3. **Run pre-commit checks**:
   ```bash
   pre-commit run --all-files
   ```
4. **Submit PRs** to main CAMEL repo if improving core modules

---

For more details, see [README.md](../README.md)
