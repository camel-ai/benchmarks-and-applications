## Description

<!-- Briefly describe the use case you are adding or the changes you are making. -->

## Use Case Folder

<!-- e.g., `benchmarks/popqa_benchmark`, `applications/agent_as_a_judge` -->

Folder path: `<benchmarks_or_applications>/<your_use_case_folder>`

## Checklist

### Folder & Naming

- [ ] Folder name matches the corresponding paper section title in snake_case
- [ ] One folder per paper section (even if covering multiple benchmarks)

### Size Limit & Data Policy

- [ ] Use case folder total size is under 10 MB (`du -sh your_folder/`)
- [ ] No datasets or large data files committed directly — data is uploaded to your own Hugging Face account and the link is provided in the README

### Required Files

- [ ] Dependency/environment file included (`pyproject.toml` recommended, or `requirements.txt` / `environment.yaml`)
- [ ] `README.md` included in the use case folder with:
  - [ ] Brief description of the use case
  - [ ] Step-by-step installation and execution instructions
  - [ ] Instructions start from `git clone` (sparse checkout recommended)
  - [ ] All required datasets listed with download links (if applicable)
  - [ ] Personally tested the full workflow from scratch — README can fully reproduce experiments and results

### Optional Files

- [ ] `.env.example` provided if the experiment requires environment variables or API keys

### Code Quality

- [ ] Code passes `pre-commit run` checks
- [ ] Followed the structure of [`example_benchmark`](./example_benchmark) as a reference

### Branch & Review

- [ ] Developed on a dedicated branch (e.g., `feat/add_popqa_benchmark`)
- [ ] Assigned `echo-yiyiyi` (Ziyi Yang) as reviewer
