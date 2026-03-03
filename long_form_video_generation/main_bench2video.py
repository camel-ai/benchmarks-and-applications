import asyncio
import os
import re
import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()  # load variables from .env into environment

from camel_bridge import ensure_camel_on_path, log_camel_version
from pipelines.bench2video_pipeline import Script2VideoPipeline
from langchain.chat_models import init_chat_model

ensure_camel_on_path()
log_camel_version()

# ============================================================================
# LITE STORY CONFIGURATION - 
# ============================================================================

LITE_STORY_INDEX = 0  # <--- Modify the number to run different stories

# Whether to use lite mode
USE_LITE_MODE = False  

# ============================================================================
# COMMAND LINE ARGUMENTS 
# ============================================================================

parser = argparse.ArgumentParser(description="Run script2video on lite stories or benchmark")
parser.add_argument(
    "--lite-idx",
    type=int,
    default=None,
    help="Run story from lite.parquet by index (0-based). Example: --lite-idx 0 for first story"
)
parser.add_argument(
    "--use-bench",
    action="store_true",
    help="Use benchmark mode with story.json"
)
parser.add_argument(
    "--bench-path",
    type=str,
    default=None,
    help="Path to bench payload JSON (must include non-empty 'characters' and 'shots'). Used when --use-bench is set."
)
args = parser.parse_args()


if args.lite_idx is not None:
    USE_LITE_MODE = True
    LITE_STORY_IDX = args.lite_idx
elif args.use_bench:
    USE_LITE_MODE = False
    LITE_STORY_IDX = LITE_STORY_INDEX
else:
    LITE_STORY_IDX = LITE_STORY_INDEX

if USE_LITE_MODE:
    print(f"\n{'=' * 80}")
    print(f"MODE: LITE STORY (Index {LITE_STORY_IDX})")
    print(f"{'=' * 80}\n")
else:
    print(f"\n{'=' * 80}")
    print(f"MODE: BENCHMARK (story.json)")
    print(f"{'=' * 80}\n")

# ============================================================================
# CONFIGURATION: Choose your CAMEL tools here
# ============================================================================

# VIDEO GENERATION TOOL: Choose one
# - "camel_sora": CAMEL Sora toolkit (recommended)
# - "camel_vertex": CAMEL Vertex AI Veo toolkit
VIDEO_TOOL = "camel_sora"  # Change this to switch video tools

# IMAGE GENERATION TOOL: Choose one
# - "camel_dalle": CAMEL toolkit with DALL-E 3
# - "camel_grok": CAMEL toolkit with Grok
# - "camel_nanobanana": Gemini 2.5 Flash Image (Nano-Banana)
IMAGE_TOOL = "camel_nanobanana"  # Using Nano-Banana for this version

# ============================================================================
# API KEYS AND BASE URLS
# ============================================================================

# Chat Model (for LLM tasks)
chat_model_name = os.getenv("CHAT_MODEL_NAME")
chat_api_key = os.getenv("CHAT_API_KEY")
chat_base_url = os.getenv("CHAT_BASE_URL")

# Video/Image Generation APIs
generation_api_key = os.getenv("GENERATION_API_KEY")
generation_base_url = os.getenv("GENERATION_BASE_URL")

required = {
    "CHAT_MODEL_NAME": chat_model_name,
    "CHAT_API_KEY": chat_api_key,
    "CHAT_BASE_URL": chat_base_url,
    "GENERATION_API_KEY": generation_api_key,
    "GENERATION_BASE_URL": generation_base_url,
}

missing = [k for k, v in required.items() if not v]
if missing:
    raise RuntimeError(
        f"Missing env vars: {', '.join(missing)}. "
        "Please copy .env.example to .env and fill them in."
    )

# Working directory
working_dir_base = Path(".working_dir/script2video_Camel")
working_dir_base.mkdir(parents=True, exist_ok=True)

# Benchmark settings
_default_local_bench = Path(__file__).resolve().parent / "bench_payload.json"
_default_vistory_bench = (
    Path(__file__).resolve().parent.parent
    / "ViStoryBench_data"
    / "ViStoryBench"
    / "03"
    / "story.json"
)

bench_path = str(_default_local_bench if _default_local_bench.exists() else _default_vistory_bench)
bench_max_shots = 50

# Lite parquet path
lite_parquet_path = Path(__file__).resolve().parent.parent / "ViStoryBench_data" / "data" / "lite" / "lite.parquet"

# ============================================================================
# LOAD STORY FROM LITE.PARQUET (if in lite mode)
# ============================================================================

def load_lite_story(story_idx: int):
    """Load a single story from lite.parquet by index."""
    try:
        import pandas as pd
    except ImportError:
        print("ERROR: pandas not installed. Please run: pip install pandas pyarrow")
        exit(1)

    print(f"\nLoading story {story_idx} from {lite_parquet_path}...")

    if not lite_parquet_path.exists():
        raise FileNotFoundError(f"Lite parquet not found: {lite_parquet_path}")

    df = pd.read_parquet(lite_parquet_path)
    total_stories = len(df)

    print(f"Total stories in lite: {total_stories}")

    if story_idx >= total_stories:
        raise ValueError(f"Story index {story_idx} out of range (0-{total_stories-1})")

    row = df.iloc[story_idx]

    # Extract story data (try different column names)
    story_id = row.get('id', f'{story_idx:02d}')
    story_text = row.get('story', row.get('text', ''))
    genre = row.get('genre', row.get('Story_type', 'Unknown'))
    genre_cn = row.get('genre_cn', '')

    if not story_text:
        raise ValueError(f"No story text found for index {story_idx}")

    print(f"\n{'=' * 80}")
    print(f"LOADED STORY")
    print(f"{'=' * 80}")
    print(f"Index: {story_idx}")
    print(f"ID: {story_id}")
    print(f"Genre: {genre} ({genre_cn})")
    print(f"Text length: {len(story_text)} characters")
    print(f"Preview: {story_text[:200]}...")
    print(f"{'=' * 80}\n")

    return {
        'index': story_idx,
        'id': story_id,
        'genre': genre,
        'genre_cn': genre_cn,
        'text': story_text,
    }

# Load lite story if in lite mode
if USE_LITE_MODE:
    lite_story_data = load_lite_story(LITE_STORY_IDX)
else:
    lite_story_data = None

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================

os.environ["OPENAI_API_KEY"] = chat_api_key
os.environ["OPENAI_API_BASE"] = chat_base_url
os.environ["OPENAI_API_BASE_URL"] = chat_base_url
os.environ["OPENAI_MODEL"] = chat_model_name
os.environ["DEFAULT_MODEL_TYPE"] = chat_model_name

# For Grok image generation
os.environ["XAI_API_KEY"] = chat_api_key  # Using chat_api_key for Grok

# For Nano-Banana (Gemini) image generation
os.environ["GOOGLE_API_KEY"] = chat_api_key  # tolerant key
os.environ.setdefault("NANOBANANA_BASE_URL", generation_base_url)  
os.environ.setdefault("NANOBANANA_API_KEY", generation_api_key)  

# ============================================================================
# HTTP/HTTPS PROXY CONFIGURATION (for downloading videos from videos.openai.com)
# ============================================================================

# Configure proxy for video downloads (videos.openai.com access)
# If you don't need proxy, comment out these lines
http_proxy = os.getenv("HTTP_PROXY")
https_proxy = os.getenv("HTTPS_PROXY")

if http_proxy:
    os.environ["HTTP_PROXY"] = http_proxy
if https_proxy:
    os.environ["HTTPS_PROXY"] = https_proxy

# Lower CLIP similarity threshold to allow intentional camera angle changes
# (e.g., wide shot → close-up is expected in cinematic language)
# Default is 0.8, lowered to 0.7 to reduce false positives
os.environ["CLIP_SIM_THRESHOLD"] = "0.7"

print(f"[Proxy] HTTP_PROXY set to: {os.environ.get('HTTP_PROXY')}")
print(f"[Proxy] HTTPS_PROXY set to: {os.environ.get('HTTPS_PROXY')}")
print(f"[Config] CLIP similarity threshold: {os.environ.get('CLIP_SIM_THRESHOLD')}")

# ============================================================================
# WORKING DIRECTORY SELECTION
# ============================================================================


def select_working_dir(base: Path) -> Path:
    timestamp_dirs = sorted(
        [
            path
            for path in base.iterdir()
            if path.is_dir() and re.fullmatch(r"\d{8}_\d{6}", path.name)
        ],
        reverse=True,
        key=lambda path: path.name,
    )
    for run_dir in timestamp_dirs:
        if not (run_dir / "final_video.mp4").exists():
            return run_dir
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return base / run_id


working_dir_path = select_working_dir(working_dir_base)
reuse_existing_dir = working_dir_path.exists()
working_dir_path.mkdir(parents=True, exist_ok=True)
working_dir = str(working_dir_path)

if reuse_existing_dir:
    print(f"Reusing working directory: {working_dir}")
else:
    print(f"Using new working directory: {working_dir}")

# ============================================================================
# TOOL INITIALIZATION
# ============================================================================

print("\n" + "=" * 80)
print("INITIALIZING TOOLS")
print("=" * 80)

# --- Image Generator ---
print(f"\n[Image Tool] Selected: {IMAGE_TOOL}")

if IMAGE_TOOL == "camel_dalle":
    from tools.image_generator.camel_image_improved import CamelImageGeneratorImproved

    image_generator = CamelImageGeneratorImproved(
        model="dall-e-3",
        size="1792x1024",  # Changed from 1024x1024 to a more compatible size
        quality="standard",
        working_directory=os.path.join(working_dir, "camel_images"),
    )
    print("  ✓ CAMEL DALL-E 3 Image Generator initialized")

elif IMAGE_TOOL == "camel_grok":
    from tools.image_generator.camel_image_improved import CamelImageGeneratorImproved

    image_generator = CamelImageGeneratorImproved(
        model="grok-2-image",
        size="1024x1024",
        quality="standard",
        working_directory=os.path.join(working_dir, "camel_images"),
    )
    print("  ✓ CAMEL Grok Image Generator initialized")

elif IMAGE_TOOL == "camel_nanobanana":
    from tools.image_generator.camel_image_nanobanana import CamelNanoBananaImageGenerator

    image_generator = CamelNanoBananaImageGenerator(
        model="gemini-2.5-flash-image",
        size="1024x1024",
        quality="standard",
        working_directory=os.path.join(working_dir, "nanobanana_images"),
        api_key=os.getenv("GOOGLE_API_KEY"),
        gateway_base_url=os.getenv("NANOBANANA_BASE_URL"),
        gateway_api_key=os.getenv("NANOBANANA_API_KEY"),
        gateway_model=os.getenv("NANOBANANA_MODEL", "nano-banana"),
    )
    print("  ✓ CAMEL Nano-Banana (Gemini 2.5 Flash Image) Generator initialized")

else:
    raise ValueError(f"Unknown IMAGE_TOOL: {IMAGE_TOOL}. Supported: 'camel_dalle', 'camel_grok', 'camel_nanobanana'")

# --- Video Generator ---
print(f"\n[Video Tool] Selected: {VIDEO_TOOL}")

if VIDEO_TOOL == "camel_sora":
    from tools.video_generator.camel_sora import CamelSoraVideoGenerator

    video_generator = CamelSoraVideoGenerator(
        api_key=generation_api_key,
        base_url=generation_base_url,
        model="sora-2",
        orientation="landscape",
        size="1280x720",
        duration=15,
    )
    print("  ✓ CAMEL Sora Video Generator initialized")

elif VIDEO_TOOL == "camel_vertex":
    from tools.video_generator.camel_vertex_improved import (
        CamelVertexVideoGeneratorImproved,
    )

    video_generator = CamelVertexVideoGeneratorImproved(
        project_id=os.getenv("GOOGLE_CLOUD_PROJECT"),
        location="us-central1",
        model_id="veo-2.0-generate-001",
        duration=15,
        aspect_ratio="16:9",
    )
    print("  ✓ CAMEL Vertex AI Veo Generator initialized")

else:
    raise ValueError(f"Unknown VIDEO_TOOL: {VIDEO_TOOL}. Only CAMEL tools are supported: 'camel_sora', 'camel_vertex'")

print("\n" + "=" * 80)
print("TOOLS READY")
print("=" * 80 + "\n")

# ============================================================================
# PIPELINE EXECUTION
# ============================================================================

# Prepare script and parameters based on mode
if USE_LITE_MODE:
    # LITE MODE: Use story text from parquet
    script = lite_story_data['text']
    user_requirement = f"Generate a video from this {lite_story_data['genre']} story. Use appropriate pacing and shot composition."
    style = "Realistic"
    actual_bench_path = None  # Don't use benchmark mode
    print(f"\n[Pipeline Config] Using LITE mode")
    print(f"  Story ID: {lite_story_data['id']}")
    print(f"  Genre: {lite_story_data['genre']}")
    print(f"  Script length: {len(script)} characters")
else:
    # BENCHMARK MODE: Use default script (will be overridden by bench_path)
    script = """
EXT. SCHOOL GYM - DAY
A group of students are practicing basketball in the gym. The gym is large and open, with a basketball hoop at one end and a large crowd of spectators at the other end. John (18, male, tall, athletic) is the star player, and he is practicing his dribble and shot. Jane (17, female, short, athletic) is the assistant coach, and she is helping John with his practice. The other students are watching the practice and cheering for John.
John: (dribbling the ball) I'm going to score a basket!
Jane: (smiling) Good job, John!
John: (shooting the ball) Yes!
Jane: (clapping) Great shot, John!
John: (dribbling the ball) I'm going to score a basket!
Jane: (smiling) Good job, John!
John: (shooting the ball) Yes!
Jane: (clapping) Great shot, John!
...
"""
    user_requirement = "Fast-paced with no more than 20 shots."
    style = "Realistic"
    actual_bench_path = args.bench_path or bench_path  # Use benchmark mode
    print(f"\n[Pipeline Config] Using BENCHMARK mode")
    print(f"  Benchmark path: {actual_bench_path}")

print(f"  User requirement: {user_requirement}")
print(f"  Style: {style}")
print(f"  Max shots: {bench_max_shots}\n")

pipeline = Script2VideoPipeline(
    chat_model=init_chat_model(
        model=chat_model_name,
        model_provider="openai",
        api_key=chat_api_key,
        base_url=chat_base_url,
    ),
    image_generator=image_generator,
    video_generator=video_generator,
    working_dir=working_dir,
)

asyncio.run(
    pipeline(
        script=script,
        user_requirement=user_requirement,
        style=style,
        bench_path=actual_bench_path,
        bench_max_shots=bench_max_shots,
    )
)
