# collaborative_software_development

Reproduction package for ChatDev-style multi-agent software generation workflows based on CAMEL.

## Setup

### Clone the GitHub Repository (recommended sparse checkout)

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set applications/collaborative_software_development
```

### Create environment and install dependencies

```bash
cd collaborative_software_development
uv venv .venv
uv sync
```

### Configure environment variables

Create a local `.env` file from `collaborative_software_development/.env.example` and fill:

- `OPENAI_API_KEY` (required)
- `OPENAI_API_BASE_URL` (optional, for OpenAI-compatible endpoints)

## Quick Start

### Build your software

Use the following command to initiate generation, replacing placeholders:

```bash
cd collaborative_software_development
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

- Evaluate generated projects:

```bash
cd collaborative_software_development
uv run python chatdev/eval_quality.py --warehouse-root "<path_to_warehouse>"
```

## Dataset notes

SRDD is not bundled in this folder.
The SRDD dataset and related resources are available in the upstream ChatDev repository:
- https://github.com/OpenBMB/ChatDev/tree/chatdev1.0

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
