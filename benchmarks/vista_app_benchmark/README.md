# VIS_APP Benchmark

**VIS_APP** benchmarking was conducted using the public repository at: https://github.com/kaboider/VIS_APP_Code.git

VIS_APP is a visual-spec-to-web-app benchmark: an agent must implement a full-stack web app from page mockups and a task description, then the harness scores the running Docker app against ground-truth UI anchors. The CAMEL paper results use the `c4` variant (no preloaded scaffold) with CAMEL as the agent.

The same repository can also run non-CAMEL coding CLIs (`claude`, `codex`, `gemini`, `cursor`, `antigravity`, `copilot`, `kimi`) through the shared `run_eval.sh` harness. See that repo's [README](https://github.com/kaboider/VIS_APP_Code) for CLI-specific setup.

## Clone the benchmark repository

```bash
git clone https://github.com/kaboider/VIS_APP_Code.git
cd VIS_APP_Code
```

## Run CAMEL

Paper runs use CAMEL on all 10 `c4` tasks. Two arms:

- **Workforce** (`_run_camel.sh`) — Coordinator + Task planner + N workers
- **Single agent** (`_run_camel_single.sh`) — one `ChatAgent` with CAMEL's official `TerminalToolkit` / `FileToolkit` / `NoteTakingToolkit`

### 1. Python environment

```bash
python3.13 -m venv .camel-venv
.camel-venv/bin/pip install camel-ai 'mcp==1.12.4'
```

`run_eval.sh --cli camel` looks for `.camel-venv/bin/python` in the repo root. Override with `CAMEL_PY=/path/to/python` if needed.

### 2. API keys

```bash
cp .env.example .env
```

Set `CAMEL_API_KEY` and `CAMEL_API_URL` (any OpenAI-compatible endpoint). `_run_camel_single.sh` loads `.env` automatically. For Workforce, export the keys first:

```bash
set -a && source .env && set +a
export OPENAI_API_KEY="$CAMEL_API_KEY"
export OPENAI_API_BASE_URL="$CAMEL_API_URL"
```

### 3. Launch

```bash
# Workforce over all 10 c4 tasks, then score
MODEL=gpt-5.6-luna ./_run_camel.sh

# Single-agent arm
MODEL=gpt-5.6-luna ./_run_camel_single.sh
```

Useful overrides: `CAMEL_WORKERS` (default 3), `CAMEL_TIMEOUT` (default 3600s), `RUNS_ROOT`.

Single task:

```bash
./run_eval.sh --task 4_forum --variant c4 --cli camel --model gpt-5.6-luna
```

Tasks: `1_newsletter`, `2_real-estate`, `3_job-board`, `4_forum`, `5_travel-booking`, `6_chat`, `7_cloud-storage`, `8_ecommerce`, `9_project-management`, `10_streaming_music-streaming`.

Outputs land under `_runs_camel_<model>/` (Workforce) or `_runs_camel_<model>_single/` (single agent). Both batch scripts retry unclean builds up to 3 times, then call `eval_all_runs.sh`. Scoring needs Docker (compose up of the agent's app) plus Playwright:

```bash
.camel-venv/bin/pip install playwright Pillow
.camel-venv/bin/playwright install chromium
FILTER='*camel*' ./eval_all_runs.sh "$RUNS_ROOT"
```

## Other agents in the same repository

CAMEL is one `--cli` backend. The same tasks and `c4` inputs can be run with other coding CLIs:

```bash
./run_eval.sh --task 4_forum --variant c4 --cli claude --model claude-sonnet-4-6
./run_all.sh  --variant c4 --cli codex  --model gpt-5.5
```

`--cli` is one of `camel`, `claude`, `codex`, `gemini`, `cursor`, `antigravity`, `copilot`, `kimi`. Install and authenticate the chosen CLI first; pin versions with the per-CLI `*_BIN` env vars documented in the [VIS_APP_Code README](https://github.com/kaboider/VIS_APP_Code).
