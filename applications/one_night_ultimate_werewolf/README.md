# One Night Ultimate Werewolf

This folder packages the CAMEL benchmark/application case for One Night Ultimate
Werewolf (ONUW) as a standalone submission for the
`camel-ai/benchmarks_and_applications` repository.

It reproduces the benchmark used to compare:

- `SingleAgentPlayer`: one CAMEL `ChatAgent` controls a player end to end.
- `MultiAgentPlayer`: one player internally orchestrates four specialized
  agents, `Analyst`, `Strategist`, `Critic`, and `Speaker`.

The benchmark includes:

- a seeded text environment adapter over the upstream `KylJin/Werewolf` code,
- fixed prompts for the single-player, four-role multi-player workflow, and
  judge,
- smoke-test and full-run configs.

Large raw experiment outputs are intentionally not committed here because the
target repository enforces a strict size limit.

## Folder Layout

- `src/one_night_ultimate_werewolf/`
  Benchmark code: players, judge, seeded environment adapter, metrics, runner,
  and report generation.
- `configs/`
  Prompt pack plus the three benchmark conditions and a smoke test.

## Requirements

- Python `3.10` to `3.14`
- A working CAMEL installation (`camel-ai`)
- Access to the upstream Werewolf repository
- `OPENAI_API_KEY` for real model runs

The benchmark was validated with Python `3.11` and CAMEL from the same code
snapshot that generated the included artifacts.

## Clone and Setup

If you only need this benchmark after cloning
`camel-ai/benchmarks_and_applications`, use sparse checkout:

```bash
git clone git@github.com:camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout init --cone
git sparse-checkout set applications/one_night_ultimate_werewolf
cd applications/one_night_ultimate_werewolf
```

Create a virtual environment and install the benchmark:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install camel-ai
python -m pip install -e .
```

## Upstream Werewolf Dependency

Clone the upstream ONUW implementation from `KylJin/Werewolf` and either:

1. place it at `one_night_ultimate_werewolf/third_party/Werewolf`, or
2. place it at the parent repository root as `Werewolf`, or
3. export `WEREWOLF_REPO_PATH=/absolute/path/to/Werewolf`

Example:

```bash
git clone git@github.com:KylJin/Werewolf.git third_party/Werewolf
```

The environment adapter injects a small compatibility shim so the upstream
environment can be imported without modifying the upstream source tree.

## Environment Variables

Copy `.env.example` if desired:

```bash
cp .env.example .env
```

Required for real runs:

```bash
export OPENAI_API_KEY=...
```

Optional:

```bash
export WEREWOLF_REPO_PATH=/absolute/path/to/Werewolf
```

If `OPENAI_API_KEY` is not set, the runner falls back to a stub model. That is
useful for local plumbing checks, but not for meaningful benchmark numbers.

## Run the Smoke Test

The smoke test runs 5 games and is intended to finish quickly:

```bash
python -m one_night_ultimate_werewolf.runner \
  --config configs/smoke_test.json \
  --output_dir results/smoke
```

Expected outputs:

- `results/smoke/onuw_smoke_test/games/`
- `results/smoke/onuw_smoke_test/judge/`
- `results/smoke/onuw_smoke_test/summary.json`
- `results/smoke/onuw_smoke_test/summary.csv`

## Run the Full Benchmark

Run the three required settings:

```bash
python -m one_night_ultimate_werewolf.runner \
  --config configs/all_single.json \
  --output_dir results/full

python -m one_night_ultimate_werewolf.runner \
  --config configs/one_multi_vs_rest_single.json \
  --output_dir results/full

python -m one_night_ultimate_werewolf.runner \
  --config configs/all_multi.json \
  --output_dir results/full
```

Then generate summary figures and tables:

```bash
python -m one_night_ultimate_werewolf.report \
  --results_dir results/full \
  --output_dir .
```

## Default Experimental Settings

- 5 players and 3 center cards
- role pool:
  `Villager, Villager, Werewolf, Werewolf, Seer, Robber, Troublemaker, Insomniac`
- 2 discussion rounds
- 1 public utterance per player per round
- player model: `gpt-4.1-mini-2025-04-14`
- judge model: `gpt-4.1-2025-04-14`
- temperature: `0`
- deterministic seeds:
  `game_seed = base_seed + i`, `role_seed = game_seed + 1`,
  `night_seed = game_seed + 2`

## Output Structure

Each experiment directory contains:

- `games/game_XXXX.json`
  Full trajectory with seeds, roles, night actions, discussion, votes, and
  metrics.
- `judge/game_XXXX.json`
  Structured LLM-as-judge output for the target player.
- `summary.json`
  Aggregate metrics.
- `summary.csv`
  Single-row CSV export of the summary.

## Regenerating Paper Artifacts

Tables and figures used in the paper can be regenerated locally from your run
outputs with:

```bash
python -m one_night_ultimate_werewolf.report \
  --results_dir results/full \
  --output_dir .
```

Full raw outputs should be stored externally or regenerated with the commands
above.

## Notes on Metric Interpretation

- `win_rate` is the test-player win rate for the configured `test_player_id`
  (`player1` by default), not a population-average policy payoff.
- `turn_efficiency` is intentionally strict: it measures whole-table vote-intent
  convergence, not whether one agent refined its belief.
- The `All-Multi` condition changes the entire population and should be read as
  a population-dynamics shift, not as a monotonic agent-count scaling result.
