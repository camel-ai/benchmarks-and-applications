# chatdev_reproduction

Reproduction package for ChatDev-style multi-agent software generation workflows based on CAMEL.

## Setup

### Clone from GitHub (recommended sparse checkout)

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set chatdev_reproduction
```

### Create environment and install dependencies

```bash
cd chatdev_reproduction
uv venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
uv sync
```

### Configure environment variables

Create a local `.env` file from `chatdev_reproduction/.env.example` and fill:

- `OPENAI_API_KEY` (required)
- `BASE_URL` (optional, for OpenAI-compatible endpoints)

## Quick Start

### Build your software

Use the following command to initiate generation, replacing placeholders:

```bash
cd chatdev_reproduction
uv run python run.py --task "[description_of_your_idea]" --name "[project_name]"
```

### Run your generated software

Once generated, your software is placed in a folder like:
`WareHouse/[project_name]_DefaultOrganization_[timestamp]`

Then run:

```bash
cd WareHouse/[project_name]_DefaultOrganization_[timestamp]
python main.py
```

### Optional utilities

- Run the visualizer service:

```bash
cd chatdev_reproduction
uv run python visualizer/app.py
```

- Evaluate generated projects:

```bash
cd chatdev_reproduction
uv run python chatdev/eval_quality.py --warehouse-root "<path_to_warehouse>"
```

## Dataset notes

`chatdev_reproduction/SRDD` is already included in this folder. No additional dataset download is required for basic reproduction.

## Citation

```bibtex
@article{chatdev,
    title = {ChatDev: Communicative Agents for Software Development},
    author = {Chen Qian and Wei Liu and Hongzhang Liu and Nuo Chen and Yufan Dang and Jiahao Li and Cheng Yang and Weize Chen and Yusheng Su and Xin Cong and Juyuan Xu and Dahai Li and Zhiyuan Liu and Maosong Sun},
    journal = {arXiv preprint arXiv:2307.07924},
    url = {https://arxiv.org/abs/2307.07924},
    year = {2023}
}
```
