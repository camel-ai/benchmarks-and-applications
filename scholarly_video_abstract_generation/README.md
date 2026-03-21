# scholarly_video_abstract_generation

This use case turns a scholarly paper PDF into a short video-summary workflow built on CAMEL-based agents.

The public entrypoint is `run_paper2video.py`. It prepares a paper workspace from a PDF, creates `content.json`, and then runs the `Preacher` pipeline.

This repository does **not** include any real API keys. Copy `config.example.yml` to `config.yml` and provide your own credentials before running the pipeline.

## Requirements

- Python 3.10+
- `ffmpeg` available on `PATH`
- Dependencies installed with:

```bash
pip install -r requirements.txt
```

## Configure Credentials

```bash
cp config.example.yml config.yml
```

Fill the required providers in `config.yml` before running the pipeline.

## Run

```bash
python run_paper2video.py \
  --input_pdf ./path/to/paper.pdf \
  --work_dir ./input/example_paper \
  --out_dir ./output \
  --config ./config.yml
```

### CLI arguments

- `--input_pdf`: path to the source PDF
- `--work_dir`: paper workspace directory; the runner copies the PDF here and writes `content.json`
- `--out_dir`: output directory used by the pipeline
- `--config`: local YAML config file

## Notes

- The runner exits early with a clear message if `config.yml` is missing.
- `memory/schedule_example.json` is required by the planning flow and is included in this use case.
- This submission intentionally excludes local experiment outputs, model weights, archives, and sensitive configuration files.

## Contributor Notes

- Develop on a dedicated branch.
- Run the repository `pre-commit` checks before opening a PR.
- Do not commit real API keys or generated outputs.
