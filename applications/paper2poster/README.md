# Paper2Poster

This is the code for the **Paper2Poster** benchmark in the CAMEL framework paper.
Paper2Poster is a multi-agent system that automatically generates editable academic posters (`.pptx`) from scientific papers (`.pdf`), paired with a comprehensive evaluation suite.

Accepted at **NeurIPS 2025 Dataset and Benchmark Track**. See the [arXiv paper](https://arxiv.org/abs/2505.21497) and [project page](https://paper2poster.github.io/) for details.

## Installation

### Clone (sparse checkout)

```bash
git clone --no-checkout https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout init --cone
git sparse-checkout set applications/paper2poster
git checkout main
cd applications/paper2poster
```

### Python dependencies

```bash
uv pip install -e .
```

Or using pip:

```bash
pip install -e .
```

### System dependencies

**LibreOffice** (required for PPTX-to-image conversion):

```bash
sudo apt install libreoffice
```

If you do not have sudo access, download the portable version from https://www.libreoffice.org/download/download-libreoffice/ and add the executable directory to your `$PATH`.

**Poppler** (required for PDF rendering):

```bash
conda install -c conda-forge poppler
```

**Playwright** (required for HTML rendering):

```bash
playwright install
```

### Download data

The logo store and poster layout training data are hosted on HuggingFace. Download and place them as follows:

```bash
# Logo store (required for automatic logo insertion)
git clone https://huggingface.co/datasets/Paper2Poster/logo_store logo_store_tmp
cp -r logo_store_tmp/conferences logo_store_tmp/institutes logo_store/
rm -rf logo_store_tmp
# Expected structure: logo_store/conferences/, logo_store/institutes/

# Poster layout training data (required for layout generation)
git clone https://huggingface.co/datasets/Paper2Poster/poster_data poster_data_tmp
cp -r poster_data_tmp/Train poster_data_tmp/Test assets/poster_data/
rm -rf poster_data_tmp
# Expected structure: assets/poster_data/Train/, assets/poster_data/Test/
```

### Environment variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
# Edit .env with your OPENAI_API_KEY
```

## Usage

### Poster Generation

Create a folder `{paper_name}` under `{dataset_dir}` and place your paper as `paper.pdf`:

```
{dataset_dir}/
  {paper_name}/
    paper.pdf
```

**High Performance** (GPT-4o for both LLM and VLM):

```bash
python -m PosterAgent.new_pipeline \
    --poster_path="${dataset_dir}/${paper_name}/paper.pdf" \
    --model_name_t="4o" \
    --model_name_v="4o" \
    --poster_width_inches=48 \
    --poster_height_inches=36
```

**Economic** (Qwen local LLM + GPT-4o VLM):

```bash
python -m PosterAgent.new_pipeline \
    --poster_path="${dataset_dir}/${paper_name}/paper.pdf" \
    --model_name_t="vllm_qwen" \
    --model_name_v="4o" \
    --poster_width_inches=48 \
    --poster_height_inches=36
```

**Local** (fully local with vLLM):

```bash
python -m PosterAgent.new_pipeline \
    --poster_path="${dataset_dir}/${paper_name}/paper.pdf" \
    --model_name_t="vllm_qwen" \
    --model_name_v="vllm_qwen_vl" \
    --poster_width_inches=48 \
    --poster_height_inches=36
```

### Adding Logos

```bash
python -m PosterAgent.new_pipeline \
    --poster_path="${dataset_dir}/${paper_name}/paper.pdf" \
    --model_name_t="4o" \
    --model_name_v="4o" \
    --poster_width_inches=48 \
    --poster_height_inches=36 \
    --conference_venue="NeurIPS"
```

### YAML Style Customization

- **Global defaults**: `config/poster.yaml`
- **Per-poster override**: Place `poster.yaml` next to your `paper.pdf`

## Evaluation

Download the evaluation dataset:

```bash
python -m PosterAgent.create_dataset
```

**PaperQuiz** evaluation:

```bash
python -m paper2poster_eval.eval_poster_pipeline \
    --paper_name="${paper_name}" \
    --poster_method="${model_t}_${model_v}_generated_posters" \
    --metric=qa
```

**VLM-as-Judge** evaluation:

```bash
python -m paper2poster_eval.eval_poster_pipeline \
    --paper_name="${paper_name}" \
    --poster_method="${model_t}_${model_v}_generated_posters" \
    --metric=judge
```

**Statistical metrics** (CLIP similarity, PPL, etc.):

```bash
python -m paper2poster_eval.eval_poster_pipeline \
    --paper_name="${paper_name}" \
    --poster_method="${model_t}_${model_v}_generated_posters" \
    --metric=stats
```

**Create PaperQuiz for your own paper**:

```bash
python -m paper2poster_eval.create_paper_questions \
    --paper_folder="Paper2Poster-data/${paper_name}"
```

## Docker

```bash
docker build -t paper2poster .
docker run --rm \
    -e OPENAI_API_KEY=<your_key> \
    -v "$(pwd)/Paper2Poster-data:/Paper2Poster-data" \
    -v "$(pwd)/output:/app/output" \
    paper2poster \
    python -m PosterAgent.new_pipeline \
    --poster_path="/Paper2Poster-data/${paper_name}/paper.pdf" \
    --model_name_t=4o \
    --model_name_v=4o \
    --poster_width_inches=48 \
    --poster_height_inches=36
```

## Citation

```bibtex
@misc{paper2poster,
      title={Paper2Poster: Towards Multimodal Poster Automation from Scientific Papers},
      author={Wei Pang and Kevin Qinghong Lin and Xiangru Jian and Xi He and Philip Torr},
      year={2025},
      eprint={2505.21497},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2505.21497},
}
```
