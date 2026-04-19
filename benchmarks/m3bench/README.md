# M3-Bench

Code for the M3-Bench evaluation section in the CAMEL framework paper.
This benchmark evaluates multi-agent systems on **multi-modal, multi-round
MCP tool-use tasks**, using CAMEL's native agent and model abstractions.

The original M3-Bench benchmark is described in
[Open-M3-Bench](https://github.com/Open-M3/Open-M3-Bench).
Our integration replaces the original model and MCP client stack with
CAMEL's `ChatAgent`, `ModelFactory`, and `MCPClient`, while preserving
the multi-round *planning–acting–checking* execution paradigm defined by
the reference pipeline.

## File Structure

| File | Description |
|---|---|
| `run_m3bench.py` | CLI entry point for running the benchmark |
| `m3bench_benchmark.py` | Core benchmark implementation (`M3BenchBenchmark`, `M3BenchAgent`, `CamelMCPHost`) |
| `pyproject.toml` | Dependency specification |
| `.env.example` | Template for required environment variables |

## Installation

Clone only this benchmark folder via sparse checkout:

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set benchmarks/m3bench
cd benchmarks/m3bench
```

Install dependencies:

```bash
pip install camel-ai[all]
```

## Dataset Preparation

Download the Open-M3-Bench dataset and MCP server configurations from the
[official repository](https://github.com/Open-M3/Open-M3-Bench).
Follow their setup instructions to install and configure the required MCP
servers.

The expected data directory layout:

```
<DATA_DIR>/
├── mcp_servers.json          # MCP server configuration
├── test_mcp_fuzzy.json       # Annotation file (fuzzy mode)
├── servers/                  # MCP server implementations
│   ├── weather_mcp.py
│   ├── wiki_mcp.py
│   └── ...
└── (image and media files)
```

## Configuration

Copy `.env.example` to `.env` and fill in the required API keys:

```bash
cp .env.example .env
```

Load the environment variables before running:

```bash
set -a && source .env && set +a
```

## Usage

```bash
python run_m3bench.py \
    --model gpt-4o \
    --data_dir /path/to/Open-M3-Bench \
    --output results.json \
    --max_step 6 \
    --max_concurrent 10 \
    --processes 5 \
    --fuzzy
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `gpt-4o` | Model identifier (e.g. `gpt-4o`, `gpt-4.1-mini`) |
| `--model_platform` | `openai` | Model platform (`openai`, `anthropic`, etc.) |
| `--data_dir` | *(required)* | Root directory of the Open-M3-Bench dataset |
| `--annotation` | `<data_dir>/test_mcp_fuzzy.json` | Path to annotation JSON |
| `--image_dir` | `<data_dir>` | Directory containing task images |
| `--mcp_config` | `<data_dir>/mcp_servers.json` | Path to MCP server configuration |
| `--output` | `m3bench_results.json` | Output file path |
| `--top_tools` | `400` | Number of tools considered during planning |
| `--max_step` | `6` | Maximum execution rounds per task |
| `--max_concurrent` | `10` | Maximum concurrent tool calls per round |
| `--processes` | `5` | Number of parallel task processes |
| `--max_new_tokens` | `32768` | Maximum generation tokens |
| `--fuzzy` | `false` | Enable fuzzy matching evaluation mode |

## Output

Results are saved as a JSON file.  Each record contains the task ID,
tool call traces across rounds, step counts, and the agent's final
response.
