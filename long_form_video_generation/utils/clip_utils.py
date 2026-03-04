# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import torch
from PIL import Image


def _find_local_clip_model(model_name: str = "ViT-B-32") -> Optional[str]:
    """
    Search for locally cached CLIP model weights.

    Priority order:
    1. Custom path from CLIP_LOCAL_PATH environment variable
    2. HuggingFace cache (manual snapshot for user-downloaded models)
    3. HuggingFace cache (standard snapshots)
    4. ModelScope cache

    Returns:
        Path to local model weights (.bin or .safetensors) or None if not found
    """
    # Check custom path from environment variable
    custom_path = os.getenv("CLIP_LOCAL_PATH")
    if custom_path and os.path.exists(custom_path):
        logging.info(f"[CLIP] Found model at custom path: {custom_path}")
        return custom_path

    # HuggingFace cache locations
    hf_cache_base = Path.home() / ".cache" / "huggingface" / "hub"

    # Model name mapping for HuggingFace
    hf_model_names = {
        "ViT-B-32": "models--timm--vit_base_patch32_clip_224.openai",
        "ViT-B-16": "models--timm--vit_base_patch16_clip_224.openai",
        "ViT-L-14": "models--timm--vit_large_patch14_clip_224.openai",
    }

    if model_name in hf_model_names:
        hf_model_dir = hf_cache_base / hf_model_names[model_name]

        # Check snapshots directory
        if hf_model_dir.exists():
            snapshots_dir = hf_model_dir / "snapshots"
            if snapshots_dir.exists():
                # Priority 1: Check manual directory (user-downloaded models)
                manual_dir = snapshots_dir / "manual"
                if manual_dir.exists():
                    # Look for .bin or .safetensors files
                    for weight_file in [
                        "open_clip_pytorch_model.bin",
                        "open_clip_model.safetensors",
                        "pytorch_model.bin",
                        "model.safetensors",
                    ]:
                        weight_path = manual_dir / weight_file
                        if weight_path.exists():
                            logging.info(
                                f"[CLIP] Found local model in manual directory: {weight_path}"
                            )
                            return str(weight_path)

                # Priority 2: Check all snapshot subdirectories
                for snapshot_dir in sorted(snapshots_dir.iterdir(), reverse=True):
                    if snapshot_dir.is_dir():
                        for weight_file in [
                            "open_clip_pytorch_model.bin",
                            "open_clip_model.safetensors",
                            "pytorch_model.bin",
                            "model.safetensors",
                        ]:
                            weight_path = snapshot_dir / weight_file
                            if weight_path.exists():
                                logging.info(
                                    f"[CLIP] Found local model in snapshot: {weight_path}"
                                )
                                return str(weight_path)

    # ModelScope cache locations
    modelscope_cache_base = Path.home() / ".cache" / "modelscope" / "hub"
    modelscope_models = {
        "ViT-B-32": "AI-ModelScope/clip-vit-base-patch32",
        "ViT-B-16": "AI-ModelScope/clip-vit-base-patch16",
        "ViT-L-14": "AI-ModelScope/clip-vit-large-patch14",
    }

    if model_name in modelscope_models:
        ms_model_dir = modelscope_cache_base / modelscope_models[model_name]
        if ms_model_dir.exists():
            for weight_file in ["pytorch_model.bin", "model.safetensors"]:
                weight_path = ms_model_dir / weight_file
                if weight_path.exists():
                    logging.info(
                        f"[CLIP] Found local model in ModelScope cache: {weight_path}"
                    )
                    return str(weight_path)

    logging.info(f"[CLIP] No local model found for {model_name}")
    return None


@lru_cache(maxsize=1)
def _load_clip(
    model_name: str = "ViT-B-32", pretrained: str = "openai"
) -> Tuple[Optional[any], Optional[any], Optional[str]]:
    """
    Load CLIP model with local-first strategy.

    Priority:
    1. Check local cache (HuggingFace, ModelScope, custom path)
    2. Try online download from HuggingFace (if local not found)
    3. Disable CLIP if all methods fail

    Environment Variables:
        CLIP_LOCAL_PATH: Custom path to CLIP model weights
        USE_LOCAL_CLIP_ONLY: Set to "1" to disable online downloads (fail if local not found)
    """
    try:
        import open_clip
    except Exception as exc:  # pragma: no cover - import guard
        logging.warning(
            "open_clip not available (run: pip install open-clip-torch): %s", exc
        )
        return None, None, None

    # Priority 1: Try loading from local cache
    local_model_path = _find_local_clip_model(model_name)

    if local_model_path:
        try:
            print(f"\n{'='*80}")
            print(f"[CLIP] Loading model {model_name} from local path...")
            print(f"[CLIP] Path: {local_model_path}")
            print(f"{'='*80}\n")
            logging.info(
                f"[CLIP] Loading model {model_name} from local path: {local_model_path}"
            )

            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=local_model_path
            )
            _tokenizer = open_clip.get_tokenizer(model_name)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(device).eval()

            print(f"\n{'='*80}")
            print("[CLIP] ✓ Model loaded successfully from local cache!")
            print(f"[CLIP] Device: {device}")
            print(f"{'='*80}\n")
            logging.info(
                f"[CLIP] ✓ Model loaded successfully from local cache on {device}"
            )
            return model, preprocess, device
        except Exception as exc:
            logging.warning(
                f"[CLIP] Failed to load from local path {local_model_path}: {exc}"
            )
            logging.warning("[CLIP] Will try online download...")

    # Check if online download is disabled
    use_local_only = os.getenv("USE_LOCAL_CLIP_ONLY", "0") == "1"
    if use_local_only:
        print(
            "\n[CLIP] ✗ No local model found and USE_LOCAL_CLIP_ONLY=1. CLIP disabled."
        )
        logging.error(
            "[CLIP] USE_LOCAL_CLIP_ONLY=1 but no local model found. CLIP disabled."
        )
        logging.error(
            "[CLIP] Please download model manually or set USE_LOCAL_CLIP_ONLY=0"
        )
        return None, None, None

    # Priority 2: Try online download from HuggingFace
    try:
        print("\n[CLIP] No local model found, attempting online download...")
        print("[CLIP] This may take several minutes...\n")
        logging.info(
            f"[CLIP] No local model found, attempting online download: {model_name} (pretrained={pretrained})"
        )
        logging.warning(
            "[CLIP] This may take several minutes and requires internet connection..."
        )

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        _tokenizer = open_clip.get_tokenizer(model_name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()

        print(f"\n[CLIP] ✓ Model downloaded and loaded successfully on {device}\n")
        logging.info(f"[CLIP] ✓ Model downloaded and loaded successfully on {device}")
        return model, preprocess, device
    except Exception as exc:  # pragma: no cover - defensive
        logging.error(f"[CLIP] Failed to load model {model_name} ({pretrained}): {exc}")
        logging.error("[CLIP] First-frame consistency checks will be DISABLED!")
        logging.error("[CLIP] To fix: Download model manually to:")
        logging.error(
            f"[CLIP]   {Path.home()}/.cache/huggingface/hub/models--timm--vit_base_patch32_clip_224.openai/snapshots/manual/"
        )
        logging.error(
            "[CLIP] Required files: open_clip_pytorch_model.bin, open_clip_config.txt, open_clip_model.safetensors"
        )
        return None, None, None


def clip_image_similarity(
    path_a: str,
    path_b: str,
    *,
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
) -> Optional[float]:
    """
    Compute cosine similarity between two images using open_clip ViT-B/32.

    Args:
        path_a: Path to first image
        path_b: Path to second image
        model_name: CLIP model variant (default: ViT-B-32)
        pretrained: Pretrained weights source (default: openai)

    Returns:
        Cosine similarity score [0.0, 1.0] or None if CLIP unavailable

    Environment Variables:
        USE_MODELSCOPE: Set to "1" to use ModelScope for model download (faster in China)
    """
    model, preprocess, device = _load_clip(model_name, pretrained)
    if model is None or preprocess is None or device is None:
        print("[CLIP] ⚠ Model not loaded, similarity check skipped.")
        logging.warning(
            "[CLIP] Model not loaded, similarity check skipped. Run 'uv sync' to install open-clip-torch."
        )
        return None

    print("[CLIP] Computing similarity between images...")
    try:
        with Image.open(path_a).convert("RGB") as img_a, Image.open(path_b).convert(
            "RGB"
        ) as img_b:
            with torch.no_grad():
                img_a_t = preprocess(img_a).unsqueeze(0).to(device)
                img_b_t = preprocess(img_b).unsqueeze(0).to(device)
                emb_a = model.encode_image(img_a_t)
                emb_b = model.encode_image(img_b_t)
                emb_a = emb_a / emb_a.norm(dim=-1, keepdim=True)
                emb_b = emb_b / emb_b.norm(dim=-1, keepdim=True)
                sim = (emb_a @ emb_b.T).item()
                print(f"[CLIP] ✓ Similarity score: {sim:.4f}")
                return float(sim)
    except Exception as exc:  # pragma: no cover - defensive
        logging.warning(
            "[CLIP] Similarity computation failed for %s vs %s: %s", path_a, path_b, exc
        )
        return None
