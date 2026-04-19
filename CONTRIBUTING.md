# Contribution Guidelines

Code for various benchmarks and applications in the CAMEL framework paper lives in this repository. This document describes how to contribute a new use case.

## Folder Organization

The repository is organized into two top-level directories:

- `benchmarks/` — contains all benchmark use cases (paper section 5).
- `applications/` — contains all application use cases (paper section 6).

Each use case folder should be placed under the appropriate top-level directory and named after its corresponding section title in the paper, using snake_case. Please refer to the latest rendered version of `CAMEL_camel-ai.tex` on Overleaf for the exact use case names.

For example, the folder for "popQA Benchmark" should be placed at `benchmarks/popqa_benchmark`, and the folder for "Agent as a Judge" should be placed at `applications/agent_as_a_judge`.

If your subsection covers multiple benchmarks, please still use one folder per paper section — each section maps to exactly one folder. You are free to organize files within that folder however you like.

(For example, the "Web Search Benchmarks" section contains multiple benchmarks, but they should all live under a single `benchmarks/web_search_benchmarks` folder.)

## Size Limit & Data Policy

- **Each use case folder must not exceed 10 MB in total size.** Please check your folder size before committing (`du -sh your_folder/`).
- **Do NOT commit datasets or large data files directly to this repository.** Instead, upload your data to your own Hugging Face account (see [Hugging Face Datasets guide](https://huggingface.co/docs/datasets/)) and share the link in your use case's `README.md`.
- Large binary files (PDFs, images, model weights, etc.) should also be hosted externally and linked in the README.

## Inside Your Use Case Folder

1. **[Required]** A dependency/environment specification file that declares the Python version and dependencies, such as `pyproject.toml` (recommended), `requirements.txt`, `environment.yaml`, etc.
   (If the core code of your implementation has already been packaged as a pip package, you don't need to include the source code — just declare it as a dependency.)
2. **[Required]** A `README.md` file describing your use case in detail, including:
   - A brief description of your use case.
   - Step-by-step installation and execution instructions that guide readers through reproducing your experiments:
     - **(Required)** Start from `git clone`. Since this repository is large, it is **(recommended)** to provide a command that allows readers to clone only your specific benchmark (e.g., using sparse checkout).
     - If your experiment requires specific datasets, list all of them in the README with download links.
     - Make sure you have personally tested the entire workflow from scratch — following your own README should fully reproduce your experiments and results.
3. **[Optional]** If your experiment requires environment variables or API keys, provide a `.env.example` file listing all required variables with example values.

**Note: We provide an [`example_benchmark`](./example_benchmark) folder at the repository root as a reference template. Please refer to its structure and README when setting up your own use case folder.** (Each new benchmark or application folder should live under `benchmarks/` or `applications/` respectively — do not place it inside the `example_benchmark` folder.)

# Submission Policy

## Formatting Before You Commit
We have configured pre-commit hooks to enforce code formatting. Please make sure your code passes all checks before committing. Run:

```bash
pip install pre-commit

pre-commit install

pre-commit run
```

This will check your code against the configured rules and automatically fix any issues.

## Submitting Code
Each use case should be developed on its own branch (e.g., `feat/add_popqa_benchmark`). When ready, create a pull request and assign `echo-yiyiyi` (Ziyi Yang) as the reviewer. She will review whether the code structure meets the requirements and either leave comments (if changes are needed) or merge (if approved).

Before requesting a review, please make sure you have completed all the checklist items in the pull request template.

If the reviewer requests changes, please address them promptly. Once updated, go to the pull request → Reviewers → click "Re-request review" to notify Ziyi for another round of review.
