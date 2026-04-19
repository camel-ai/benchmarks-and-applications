# long_form_video_generation

This use case demonstrates a **bench-driven long-form video generation** pipeline built on CAMEL toolkits.
Given a **bench JSON** (script + characters + shots), the pipeline generates per-shot frames/videos and stitches them into a final video.

> This repo does NOT ship any real API keys. You must configure your own keys via `.env`.

---

## 1) Get the code (from `git clone`)

### Option A (recommended): sparse checkout (clone only this folder)
```bash
git clone --filter=blob:none --no-checkout https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications

git sparse-checkout init --cone
git sparse-checkout set applications/long_form_video_generation

git checkout main

### Option B (recommended): sparse checkout (clone only this folder)
git clone https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications

2) Requirements

Python: 3.10+
    ffmpeg is required by moviepy for video writing/concatenation.
        macOS: brew install ffmpeg
        Ubuntu: sudo apt-get update && sudo apt-get install -y ffmpeg

3) Install dependencies
    python -m venv .venv
    # Linux/macOS:
    source .venv/bin/activate
    # Windows:
    # .venv\Scripts\activate
    Install dependencies:
        pip install -r long_form_video_generation/requirements.txt

4) Configure API keys via .env
    cp long_form_video_generation/.env.example .env
    Fill the required variables in .env:
        CHAT_MODEL_NAME
        CHAT_API_KEY
        CHAT_BASE_URL
        GENERATION_API_KEY
        GENERATION_BASE_URL
    Optional variables:
        HTTP_PROXY, HTTPS_PROXY (only if your network requires a proxy)
        NANOBANANA_MODEL (optional)
        GOOGLE_CLOUD_PROJECT (only if using Vertex Veo)
    (Optional) Validate your .env quickly:
        python long_form_video_generation/dummy.example.py

5) Prepare input data (Bench JSON)
    5.1 Bench JSON schema (required)
        The pipeline requires a single JSON file with:
            shots: non-empty list
            characters: non-empty list
            script: optional string (recommended)

    Minimal example:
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

    5.2 Using the provided examples (characters + shots)
        If you already have:
            a shots example JSON (a list of shot objects)
            bench_characters.json (a list of character objects)
        You must wrap them into a single payload file like:
            {
  "script": "",
  "characters": [ ... contents of bench_characters.json ... ],
  "shots": [ ... contents of your shots list json ... ]
}
        A simple Python merge helper (optional):
        python - << 'PY'
import json
from pathlib import Path

chars = json.loads(Path("long_form_video_generation/bench_characters.json").read_text(encoding="utf-8"))
shots = json.loads(Path("long_form_video_generation/bench_shots.json").read_text(encoding="utf-8"))

payload = {"script": "", "characters": chars, "shots": shots}
Path("long_form_video_generation/bench_payload.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print("Wrote long_form_video_generation/bench_payload.json")
PY

6) Run
    6.1 Benchmark mode (recommended)
        Important: the current entry script uses a hard-coded bench_path variable.
Before running, please update bench_path in long_form_video_generation/main_bench2video.py to point to your bench file, e.g.:
        bench_path = str(Path(__file__).resolve().parent / "bench_payload.json")
    Then run:
        python long_form_video_generation/main_bench2video.py \
            --use-bench \
            --bench-path long_form_video_generation/bench_payload.json
    6.2 Lite mode (optional)
    The script also supports lite mode using a parquet dataset. You must prepare the dataset at the expected path.
Run:
    python long_form_video_generation/main_bench2video.py --lite-idx 0

7) Outputs
    .working_dir/script2video_Camel/<timestamp>/
    Key artifacts include (example):
        characters.json
        character_portraits_registry.json
        character_portraits/*
        shots/<shot_idx>/* (frames, reports, per-shot video)
        final_video.mp4

8) Configurations
    In main_bench2video.py, you can switch tools:
        VIDEO_TOOL: camel_sora or camel_vertex
        IMAGE_TOOL: camel_dalle, camel_grok, or camel_nanobanana

9) Troubleshooting
    If you see “Bench payload must include non-empty shots list.”: your JSON shots is empty.
    If you see “Bench payload must include character definitions.”: your JSON characters is missing/empty.
    If moviepy fails: ensure ffmpeg is installed.
    If you are behind a firewall: set HTTP_PROXY / HTTPS_PROXY in .env.

10) Notes for contributors (PR)
    Develop on a dedicated branch, e.g. feat/add_long_form_video_generation.
    Follow the repository pre-commit hooks if enabled.
    When creating a PR, request review from echo-yiyiyi (per repo guideline).
