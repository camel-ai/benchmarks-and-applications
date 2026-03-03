# long_form_video_generation

This use case demonstrates a **bench-driven long-form video generation** pipeline built on CAMEL toolkits.
Given a **bench JSON** (`script` + `characters` + `shots`), the pipeline generates per-shot frames/videos and stitches them into a final video.

> This repo does NOT ship any real API keys. You must configure your own keys via `.env`.

---

## 1) Get the code (from `git clone`)

### Option A (recommended): sparse checkout (clone only this folder)

```bash
git clone --filter=blob:none --no-checkout https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications

git sparse-checkout init --cone
git sparse-checkout set long_form_video_generation

git checkout main
```

### Option B: clone the whole repo

```bash
git clone https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
```

---

## 2) Requirements

- Python: **3.10+**
- `ffmpeg` is required by `moviepy` for video writing/concatenation.
  - macOS: `brew install ffmpeg`
  - Ubuntu: `sudo apt-get update && sudo apt-get install -y ffmpeg`

---

## 3) Install dependencies

Create and activate a virtual environment (example):

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r long_form_video_generation/requirements.txt
```

---

## 4) Configure API keys via `.env`

Copy the example file:

```bash
cp long_form_video_generation/.env.example .env
```

Fill the required variables in `.env`:

- `CHAT_MODEL_NAME`
- `CHAT_API_KEY`
- `CHAT_BASE_URL`
- `GENERATION_API_KEY`
- `GENERATION_BASE_URL`

Optional variables:

- `HTTP_PROXY`, `HTTPS_PROXY` (only if your network requires a proxy)

(Optional) Validate your `.env` quickly:

```bash
python long_form_video_generation/dummy.example.py
```

> If you don't include `dummy.example.py` in this folder, simply skip the command above.

---

## 5) Prepare input data (Bench JSON)

### 5.1 Bench JSON schema (required)

The pipeline requires **one JSON file** with:

- `shots`: non-empty list
- `characters`: non-empty list
- `script`: optional string (recommended)

Minimal example:

```json
{
  "script": "Your long-form script here (optional but recommended).",
  "characters": [
    {
      "identifier_in_scene": "Character A",
      "is_visible": true,
      "static_features": "appearance description",
      "dynamic_features": "realistic_human"
    }
  ],
  "shots": [
    {
      "idx": 0,
      "visual_desc": "Describe what appears in this shot (setting + camera + action).",
      "audio_desc": "",
      "scene": "Scene / location text (optional)",
      "cam_idx": 0
    }
  ]
}
```

### 5.2 Using the provided examples (characters + shots)

This folder provides two example files:

- `long_form_video_generation/bench_characters.json` (a JSON **list** of character objects)
- `long_form_video_generation/bench_storyboard.json` (a JSON **list** of shot objects)

> If your local filenames are `bench_characters` / `bench_storyboard` without the `.json` extension, please rename them to `*.json` for clarity.

You must merge them into a single payload file:

```json
{
  "script": "",
  "characters": [ ... contents of bench_characters.json ... ],
  "shots": [ ... contents of bench_storyboard.json ... ]
}
```

A simple Python merge helper:

```bash
python - << 'PY'
import json
from pathlib import Path

chars = json.loads(Path("long_form_video_generation/bench_characters.json").read_text(encoding="utf-8"))
shots = json.loads(Path("long_form_video_generation/bench_storyboard.json").read_text(encoding="utf-8"))

payload = {"script": "", "characters": chars, "shots": shots}
Path("long_form_video_generation/bench_payload.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print("Wrote long_form_video_generation/bench_payload.json")
PY
```

---

## 6) Run

### 6.1 Benchmark mode (recommended)

Run with a bench payload JSON:

```bash
python long_form_video_generation/main_bench2video.py \
  --use-bench \
  --bench-path long_form_video_generation/bench_payload.json
```

### 6.2 Lite mode (optional)

The script also supports lite mode using a parquet dataset. You must prepare the dataset at the expected path.

```bash
python long_form_video_generation/main_bench2video.py --lite-idx 0
```

---

## 7) Outputs

Outputs are written under:

```text
.working_dir/script2video_Camel/<timestamp>/
```

Key artifacts include (example):

- `characters.json`
- `character_portraits_registry.json`
- `character_portraits/*`
- `shots/<shot_idx>/*` (frames, reports, per-shot video)
- `final_video.mp4`

---

## 8) Configurations

In `main_bench2video.py`, you can switch tools:

- `VIDEO_TOOL`: `camel_sora` or `camel_vertex`
- `IMAGE_TOOL`: `camel_dalle`, `camel_grok`, or `camel_nanobanana`

---

## 9) Troubleshooting

- If you see `Bench payload must include non-empty shots list.`: your JSON `shots` is empty.
- If you see `Bench payload must include character definitions.`: your JSON `characters` is missing/empty.
- If `moviepy` fails: ensure `ffmpeg` is installed.
- If you are behind a firewall: set `HTTP_PROXY` / `HTTPS_PROXY` in `.env`.

---

## 10) Notes for contributors (PR)

- Develop on a dedicated branch, e.g. `feat/add_long_form_video_generation`.
- Follow the repository pre-commit hooks if enabled.
- When creating a PR, request review from `echo-yiyiyi` (per repo guideline).
