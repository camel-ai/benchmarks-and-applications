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
import os
import re
import shutil
import json
import logging
import asyncio
import time
import base64
import requests
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Literal, Optional, Tuple
import numpy as np
from moviepy import VideoFileClip, concatenate_videoclips
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
from PIL import Image
from agents import (
    CharacterExtractor,
    CharacterPortraitsGenerator,
    CameraImageGenerator,
    ReferenceImageSelector,
    StoryboardArtist,
)
from interfaces import (
    Camera,
    CharacterInScene,
    ImageOutput,
    ShotBriefDescription,
    ShotDescription,
)
from utils.model_call_logger import ModelCallLogger

from utils.bench_utils import load_bench_payload
from utils.clip_utils import clip_image_similarity

from tools.image_generator.base import BaseImageGenerator
from tools.video_generator.base import BaseVideoGenerator
from camel_bridge.society_reference_images import run_camel_reference_society
from agents.camera_tree_orchestrator import CameraTreeOrchestrator


class Script2VideoPipeline:
    """
    0. Generate character list from script

    1.1 Generate shot descriptions (brief description) from script
    1.2 Generate character portraits from character descriptions

    2.1 Build camera tree  [depends on 1.1]
    2.2 Decompose brief descriptions into detailed descriptions  [depends on 1.1]

    3.1 Find the first shot of the root camera, generate the first frame of that shot  [depends on 2.1 2.2]
    3.2 Start coroutines for each camera,

    3.2.1 Generate transition video, obtain the first frame of this camera
    3.2.2 Start coroutines for all subsequent shots in this camera, generate each shot

    3.2.2.1 Generate the first frame of this shot (parent camera's shot must be generated first)
    3.2.2.2 Generate the last frame of this shot
    3.2.2.3 Generate the video for this shot

    """

    """
    ----{working_dir}
        |---- characters.json
        |---- character_portraits_registry.json
        |---- character_portraits
        |       |---- {character_idx}_{character_identifier_in_scene}
        |                  |---- front.png
        |                  |---- side.png
        |                  |---- back.png
        |
        |---- shots
        |       |---- {shot_idx}
        |               |
        |               |---- shot_description.json
        |               |---- first_frame_selector_output.json
        |               |---- last_frame_selector_output.json
        |               |---- first_frame.png
        |               |---- last_frame.png
        |               |---- video.mp4
        |       |---- final_video.mp4
    """

    # events
    character_portrait_events = {}  # Set by step 0, marked complete by 1.2, character_idx -> asyncio.Event
    shot_desc_events = {}  # Set by step 1.1, marked complete by 2.2, shot_idx -> asyncio.Event
    frame_events = {}  # Set by step 2.2, marked complete by 3.2.2.1 or 3.1, shot_idx -> frame_type -> asyncio.Event

    def __init__(
        self,
        chat_model: str,
        image_generator: BaseImageGenerator,
        video_generator: BaseVideoGenerator,
        working_dir: str,
        max_first_frame_attempts: int = 4,
        first_frame_diff_threshold: float = 0.1,
        first_frame_retry_backoff: float = 0.5,
        max_video_attempts: int = 1,
    ):
        self.chat_model = chat_model
        self.image_generator = image_generator
        self.video_generator = video_generator
        self.working_dir = working_dir
        os.makedirs(self.working_dir, exist_ok=True)

        self.character_extractor = CharacterExtractor(chat_model=self.chat_model)
        self.character_portraits_generator = CharacterPortraitsGenerator(
            image_generator=self.image_generator
        )
        self.storyboard_artist = StoryboardArtist(chat_model=self.chat_model)
        self.camera_image_generator = CameraImageGenerator(
            chat_model=self.chat_model,
            image_generator=self.image_generator,
            video_generator=self.video_generator,
        )
        self.reference_image_selector = ReferenceImageSelector(
            chat_model=self.chat_model
        )

        # Track per-model call counts (image/video) and persist incrementally.
        self.model_call_counts: Dict[str, int] = {}
        self._model_count_lock = asyncio.Lock()
        self._model_counts_path = os.path.join(
            self.working_dir, "model_call_counts.json"
        )
        self._patch_generators_for_tracking()

        self.max_first_frame_attempts = max(1, max_first_frame_attempts)
        self.first_frame_diff_threshold = first_frame_diff_threshold
        self.first_frame_retry_backoff = max(0.0, first_frame_retry_backoff)
        self.max_video_attempts = max(1, max_video_attempts)
        self.first_frame_signature_size = 64
        self.clip_similarity_threshold = float(os.getenv("CLIP_SIM_THRESHOLD", "0.8"))
        self.llm_review_enabled = os.getenv("LLM_REVIEW_ENABLED", "1") == "1"
        self.llm_review_model = os.getenv("LLM_REVIEW_MODEL", "gemini-2.5-pro")
        self.llm_review_base = (
            os.getenv("LLM_REVIEW_BASE")
            or os.getenv("OPENAI_API_BASE")
            or os.getenv("OPENAI_API_BASE_URL")
        )
        self.llm_review_key = os.getenv("LLM_REVIEW_KEY") or os.getenv("OPENAI_API_KEY")
        self.first_frame_reports: List[Dict[str, Any]] = []
        self.video_generation_reports: List[Dict[str, Any]] = []
        self.sora_log_path = os.path.join(self.working_dir, "sora_call_log.jsonl")
        self.model_call_logger = ModelCallLogger(
            os.path.join(self.working_dir, "model_call_log.jsonl")
        )
        self.camel_society_shot_descriptions: Dict[int, ShotDescription] = {}
        self.use_camel_reference_society = (
            os.getenv("USE_CAMEL_SOCIETY_REFERENCES", "0") == "1"
        )
        self._camel_structured_scene_cache: Optional[List[Dict[str, Any]]] = None

        # Camera Tree Orchestrator - conversational approach instead of DAG
        self.use_camera_tree_orchestrator = (
            os.getenv("USE_CAMERA_TREE_ORCHESTRATOR", "1") == "1"
        )
        self.camera_tree_orchestrator = (
            CameraTreeOrchestrator(
                llm_backend=None,  # Use rule-based for now, can add LLM later
                use_camel_framework=False,
                enable_adaptive_retry=True,
                max_conversation_turns=10,
            )
            if self.use_camera_tree_orchestrator
            else None
        )

    @staticmethod
    def _safe_remove(path: str) -> None:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                logging.warning(f"Failed to remove incomplete file at {path}")

    def _infer_model_name(self, generator: Any, fallback: str) -> str:
        return getattr(generator, "model", fallback)

    async def _record_model_call(self, model_name: str) -> None:
        async with self._model_count_lock:
            self.model_call_counts[model_name] = (
                self.model_call_counts.get(model_name, 0) + 1
            )
            try:
                with open(self._model_counts_path, "w", encoding="utf-8") as f:
                    json.dump(self.model_call_counts, f, ensure_ascii=False, indent=2)
            except Exception as exc:
                logging.warning("Failed to persist model call counts: %s", exc)

    def _patch_generators_for_tracking(self) -> None:
        """
        Monkey-patch image/video generators so every call is counted immediately.
        """
        # Image generator
        if hasattr(self.image_generator, "generate_single_image"):
            orig_img = self.image_generator.generate_single_image
            model_name = self._infer_model_name(
                self.image_generator, type(self.image_generator).__name__
            )

            async def wrapped_img(*args, **kwargs):
                try:
                    return await orig_img(*args, **kwargs)
                finally:
                    await self._record_model_call(model_name)

            self.image_generator.generate_single_image = wrapped_img  # type: ignore

        # Video generator
        if hasattr(self.video_generator, "generate_single_video"):
            orig_vid = self.video_generator.generate_single_video
            model_name = self._infer_model_name(
                self.video_generator, type(self.video_generator).__name__
            )

            async def wrapped_vid(*args, **kwargs):
                try:
                    return await orig_vid(*args, **kwargs)
                finally:
                    await self._record_model_call(model_name)

            self.video_generator.generate_single_video = wrapped_vid  # type: ignore

    def _encode_image_b64(self, path: str) -> Optional[str]:
        try:
            with open(path, "rb") as f:
                data = f.read()
            return "data:image/png;base64," + base64.b64encode(data).decode("utf-8")
        except Exception as exc:
            logging.warning("Failed to base64-encode image %s: %s", path, exc)
            return None

    def _get_camera_type(self, shot_desc: str) -> str:
        """
        Extract camera type from shot description.

        Returns:
            Camera type: 'extreme_wide', 'wide', 'full', 'medium_long', 'medium',
                        'medium_close', 'close', 'extreme_close', or 'unknown'
        """
        desc_lower = shot_desc.lower()

        # Camera type keywords in order of specificity
        camera_types = [
            ("extreme close up", "extreme_close"),
            ("extreme close-up", "extreme_close"),
            ("close up", "close"),
            ("close-up", "close"),
            ("medium close up", "medium_close"),
            ("medium close-up", "medium_close"),
            ("medium long shot", "medium_long"),
            ("medium long-shot", "medium_long"),
            ("medium shot", "medium"),
            ("medium-shot", "medium"),
            ("full shot", "full"),
            ("full-shot", "full"),
            ("wide shot", "wide"),
            ("wide-shot", "wide"),
            ("extreme wide", "extreme_wide"),
            ("establishing shot", "extreme_wide"),
        ]

        for keyword, camera_type in camera_types:
            if keyword in desc_lower:
                return camera_type

        return "unknown"

    def _calculate_camera_change_magnitude(
        self, prev_camera_type: str, curr_camera_type: str
    ) -> int:
        """
        Calculate the magnitude of camera type change.

        Returns:
            0: No change or unknown
            1: Minor change (one level)
            2: Moderate change (2-3 levels)
            3: Major change (4+ levels, e.g., wide → close-up)
        """
        # Camera type scale from widest to closest
        camera_scale = {
            "extreme_wide": 0,
            "wide": 1,
            "full": 2,
            "medium_long": 3,
            "medium": 4,
            "medium_close": 5,
            "close": 6,
            "extreme_close": 7,
            "unknown": -1,
        }

        prev_level = camera_scale.get(prev_camera_type, -1)
        curr_level = camera_scale.get(curr_camera_type, -1)

        # If either is unknown, can't determine change
        if prev_level == -1 or curr_level == -1:
            return 0

        diff = abs(curr_level - prev_level)

        if diff == 0:
            return 0  # No change
        elif diff == 1:
            return 1  # Minor change (e.g., medium → medium close-up)
        elif diff <= 3:
            return 2  # Moderate change (e.g., wide → medium)
        else:
            return 3  # Major change (e.g., wide → close-up)

    def _get_adaptive_clip_threshold(
        self,
        current_shot_idx: int,
        parent_shot_idx: Optional[int],
        shot_descriptions: List[Any],
    ) -> float:
        """
        Calculate adaptive CLIP threshold based on camera type change.

        Logic:
        - Major camera change (wide→close-up): 0.65 (very relaxed, intentional cinematic cut)
        - Moderate camera change (wide→medium): 0.70 (relaxed)
        - Minor camera change (medium→medium close-up): 0.75 (slightly relaxed)
        - No camera change (same type): 0.80 (strict, expect high consistency)
        - Unknown: Use default threshold (0.70)
        """
        base_threshold = self.clip_similarity_threshold

        # If no parent shot, use base threshold
        if parent_shot_idx is None:
            return base_threshold

        try:
            curr_shot = shot_descriptions[current_shot_idx]
            prev_shot = shot_descriptions[parent_shot_idx]

            curr_camera_type = self._get_camera_type(curr_shot.visual_desc)
            prev_camera_type = self._get_camera_type(prev_shot.visual_desc)

            change_magnitude = self._calculate_camera_change_magnitude(
                prev_camera_type, curr_camera_type
            )

            # Adaptive thresholds based on camera change
            if change_magnitude == 3:
                # Major change (e.g., wide → close-up): Very relaxed
                adaptive_threshold = 0.65
                print(
                    f"[CLIP Adaptive] Major camera change ({prev_camera_type} → {curr_camera_type}), threshold: {adaptive_threshold}"
                )
            elif change_magnitude == 2:
                # Moderate change: Relaxed
                adaptive_threshold = 0.70
                print(
                    f"[CLIP Adaptive] Moderate camera change ({prev_camera_type} → {curr_camera_type}), threshold: {adaptive_threshold}"
                )
            elif change_magnitude == 1:
                # Minor change: Slightly relaxed
                adaptive_threshold = 0.75
                print(
                    f"[CLIP Adaptive] Minor camera change ({prev_camera_type} → {curr_camera_type}), threshold: {adaptive_threshold}"
                )
            elif change_magnitude == 0 and curr_camera_type != "unknown":
                # No change, same camera type: Strict
                adaptive_threshold = 0.80
                print(
                    f"[CLIP Adaptive] Same camera type ({curr_camera_type}), threshold: {adaptive_threshold}"
                )
            else:
                # Unknown camera type: Use base threshold
                adaptive_threshold = base_threshold
                print(
                    f"[CLIP Adaptive] Unknown camera types, using base threshold: {adaptive_threshold}"
                )

            return adaptive_threshold

        except Exception as exc:
            logging.warning(
                f"[CLIP Adaptive] Failed to calculate adaptive threshold: {exc}, using base threshold"
            )
            return base_threshold

    def _llm_review_images(
        self, ref_path: str, cand_path: str, clip_sim: Optional[float]
    ) -> Dict[str, Any]:
        """
        Call LLM (OpenAI-compatible /chat/completions) to judge if two images depict
        consistent first frames. Returns dict with accepted(bool), raw_response(str).

        Timeout Configuration:
            - Connection timeout: 60 seconds
            - Read timeout: 180 seconds
            - Retry attempts: 3 with exponential backoff
        """
        if not (
            self.llm_review_enabled
            and self.llm_review_key
            and self.llm_review_base
            and self.llm_review_model
        ):
            return {"accepted": False, "status": "llm_disabled"}

        ref_b64 = self._encode_image_b64(ref_path)
        cand_b64 = self._encode_image_b64(cand_path)
        if not ref_b64 or not cand_b64:
            return {"accepted": False, "status": "encode_failed"}

        url = self.llm_review_base.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.llm_review_key}",
            "Content-Type": "application/json",
        }
        prompt = (
            "You are a strict visual consistency judge for first frames in a video sequence. "
            "Compare the reference image (previous shot) and the candidate image (current shot). "
            "If they show the same characters, identities, and overall scene continuity, respond YES. "
            "If not, respond NO. Do not add explanations."
        )
        payload = {
            "model": self.llm_review_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                            + (
                                f" CLIP similarity: {clip_sim:.3f}"
                                if clip_sim is not None
                                else ""
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": ref_b64}},
                        {"type": "image_url", "image_url": {"url": cand_b64}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 10,
        }

        # Build proxy configuration from environment variables (same as video download)
        proxies = {}
        http_proxy = os.getenv("HTTP_PROXY") or os.getenv("http_proxy")
        https_proxy = os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")
        if http_proxy:
            proxies["http"] = http_proxy
        if https_proxy:
            proxies["https"] = https_proxy

        # Retry logic with exponential backoff (similar to video download)
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                print(
                    f"[LLM Review] Attempt {attempt}/{max_retries}: Calling {self.llm_review_model} to verify first-frame consistency..."
                )
                print(
                    f"[LLM Review] CLIP similarity: {clip_sim:.4f} (threshold: {self.clip_similarity_threshold})"
                )

                # Increased timeout from 20s to (60s connect, 180s read) to handle slow networks and vision models
                # Support proxy configuration (inherited from environment variables)
                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=(60, 180),
                    proxies=proxies if proxies else None,
                )
                resp.raise_for_status()
                data = resp.json()
                content = (
                    data.get("choices", [{}])[0].get("message", {}).get("content", "")
                )
                accepted = str(content).strip().lower().startswith("y")

                print(
                    f"[LLM Review] ✓ Response: {content.strip()} (accepted={accepted})"
                )
                return {
                    "accepted": accepted,
                    "status": "llm_ok",
                    "raw_response": content,
                }
            except requests.exceptions.Timeout as exc:
                logging.warning(
                    f"[LLM Review] Attempt {attempt}/{max_retries} timed out: {exc}"
                )
                if attempt < max_retries:
                    wait_time = 2**attempt  # Exponential backoff: 2s, 4s, 8s
                    print(
                        f"[LLM Review] Timeout on attempt {attempt}, retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
                else:
                    logging.error(
                        f"[LLM Review] All {max_retries} attempts timed out. LLM review failed."
                    )
                    print(
                        "[LLM Review] ✗ All retry attempts exhausted. Skipping LLM review."
                    )
                    return {
                        "accepted": False,
                        "status": "llm_timeout",
                        "error": str(exc),
                    }
            except requests.exceptions.RequestException as exc:
                logging.warning(
                    f"[LLM Review] Attempt {attempt}/{max_retries} failed with network error: {exc}"
                )
                if attempt < max_retries:
                    wait_time = 2**attempt
                    print(
                        f"[LLM Review] Network error on attempt {attempt}, retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
                else:
                    logging.error(
                        f"[LLM Review] All {max_retries} attempts failed. LLM review failed."
                    )
                    print(f"[LLM Review] ✗ Network error after all retries: {exc}")
                    return {
                        "accepted": False,
                        "status": "llm_network_error",
                        "error": str(exc),
                    }
            except Exception as exc:
                logging.warning(f"[LLM Review] Unexpected error: {exc}")
                print(f"[LLM Review] ✗ Unexpected error: {exc}")
                return {"accepted": False, "status": "llm_error", "error": str(exc)}

    @staticmethod
    def _validate_video_file(path: str) -> bool:
        if not os.path.exists(path):
            logging.warning(
                f"Video file validation skipped because {path} does not exist."
            )
            return False
        try:
            clip = VideoFileClip(path)
            clip.close()
            return True
        except Exception as exc:
            logging.warning(f"Video file at {path} failed validation: {exc}")
            return False

    def _generate_placeholder_video(
        self, frame_paths: List[str], output_path: str
    ) -> bool:
        available_paths = [path for path in frame_paths if os.path.exists(path)]
        if not available_paths:
            logging.warning(
                "Cannot build placeholder video at %s because no frame images exist.",
                output_path,
            )
            return False

        placeholder = None
        try:
            # IMPORTANT: Use the same resolution as Sora videos to ensure proper concatenation
            TARGET_SIZE = (1280, 720)  # Match Sora's default resolution

            per_clip_duration = max(1.0, 4.0 / len(available_paths))
            frames = []
            for path in available_paths:
                try:
                    img = Image.open(path).convert("RGB")
                    # Always resize to target resolution for consistency
                    img = img.resize(TARGET_SIZE, Image.BICUBIC)
                    frames.append(np.array(img))
                except Exception as exc:
                    logging.warning(
                        "Failed to load placeholder frame %s: %s", path, exc
                    )
            if not frames:
                logging.warning(
                    "No usable frames for placeholder video at %s.", output_path
                )
                return False

            logging.info(
                f"[Placeholder] Creating video clip with {len(frames)} frames..."
            )
            placeholder = ImageSequenceClip(
                frames, durations=[per_clip_duration] * len(frames)
            )

            logging.info(f"[Placeholder] Writing video file to {output_path}...")
            # Write with minimal logging to avoid potential hangs
            placeholder.write_videofile(
                output_path,
                fps=24,
                codec="libx264",
                audio=False,
                logger=None,
                preset="ultrafast",  # Faster encoding to reduce hang risk
            )

            # Verify the file was created
            if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                logging.error(
                    f"[Placeholder] Video file not created or empty: {output_path}"
                )
                return False

            logging.info(
                f"[Placeholder] Generated placeholder video at {output_path} with resolution {TARGET_SIZE[0]}x{TARGET_SIZE[1]}"
            )
            return True
        except Exception as exc:
            logging.error(
                f"[Placeholder] Failed to save placeholder video at {output_path}: {exc}"
            )
            import traceback

            traceback.print_exc()
            return False
        finally:
            # Always cleanup MoviePy resources
            if placeholder is not None:
                try:
                    logging.info("[Placeholder] Cleaning up clip resources...")
                    placeholder.close()
                except Exception as e:
                    logging.warning(f"[Placeholder] Error closing clip: {e}")

    def _compute_signature(self, path: str) -> Optional[np.ndarray]:
        if not os.path.exists(path):
            return None
        try:
            image = (
                Image.open(path)
                .convert("RGB")
                .resize(
                    (self.first_frame_signature_size, self.first_frame_signature_size)
                )
            )
            arr = np.asarray(image, dtype=np.float32) / 255.0
            return arr.mean(axis=2)
        except Exception as exc:
            logging.warning("Unable to compute signature for %s: %s", path, exc)
            return None

    @staticmethod
    def _signature_diff(
        sig_a: Optional[np.ndarray], sig_b: Optional[np.ndarray]
    ) -> Optional[float]:
        if sig_a is None or sig_b is None:
            return None
        return float(np.mean(np.abs(sig_a - sig_b)))

    @staticmethod
    def _is_content_similarity_error(error_message: str) -> bool:
        """
        Check if error is a Sora content similarity violation.

        Detects Chinese and English error messages for third-party content similarity.
        """
        error_lower = error_message.lower()
        # Chinese API message: "This content may violate regulations on third-party content similarity"
        # English: content similarity, third-party similarity
        similarity_keywords = [
            "\u5185\u5bb9\u76f8\u4f3c",  # content similarity (Chinese API error)
            "\u7b2c\u4e09\u65b9\u5185\u5bb9\u76f8\u4f3c\u6027",  # third-party content similarity (Chinese API error)
            "content similarity",
            "third-party similarity",
            "third party similarity",
        ]
        return any(keyword in error_lower for keyword in similarity_keywords)

    @staticmethod
    def _modify_prompt_for_uniqueness(
        original_prompt: str, retry_level: int = 1
    ) -> str:
        """
        Modify image generation prompt to reduce content similarity with existing works.

        Strategy: Add artistic style variations that make the image more unique while
        preserving the core content.

        Args:
            original_prompt: Original image generation prompt
            retry_level: 1-3, higher = more aggressive style modifications

        Returns:
            Modified prompt with style variations
        """
        # Style modifiers by retry level (increasing uniqueness)
        style_modifiers = {
            1: [
                "unique artistic interpretation",
                "unusual camera angle",
                "dramatic lighting with strong shadows",
                "stylized composition",
            ],
            2: [
                "impressionistic oil painting style",
                "bird's eye view perspective",
                "warm golden hour lighting",
                "high contrast with vivid colors",
            ],
            3: [
                "abstract geometric interpretation",
                "extreme close-up with shallow depth of field",
                "surreal dream-like atmosphere",
                "monochromatic color palette with single accent color",
            ],
        }

        modifiers = style_modifiers.get(retry_level, style_modifiers[1])
        style_suffix = ", ".join(modifiers)

        # Add style suffix to make image more unique
        modified_prompt = f"{original_prompt}, {style_suffix}"

        logging.info(
            f"[Content Similarity] Modified prompt (level {retry_level}): Added style variations"
        )
        return modified_prompt

    @staticmethod
    def _write_json(path: str, payload: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _append_jsonl(self, path: str, payload: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _load_cached_first_frame_report(self, shot_idx: int) -> None:
        report_path = os.path.join(
            self.working_dir, "shots", f"{shot_idx}", "first_frame_report.json"
        )
        if not os.path.exists(report_path):
            return
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logging.warning(
                "Failed to load cached first frame report for shot %s: %s",
                shot_idx,
                exc,
            )
            return
        summary = {
            "shot_idx": shot_idx,
            "report_path": report_path,
            "clip_similarity": payload.get("clip_similarity"),
            "accepted_attempt": payload.get("accepted_attempt"),
            "total_attempts": payload.get("total_attempts"),
            "reference_frame_path": payload.get("reference_frame_path"),
            "clip_threshold": payload.get("clip_threshold"),
            "status": payload.get("status"),
        }
        self.first_frame_reports.append(summary)

    def _record_first_frame_report(
        self,
        shot_idx: int,
        frame_type: str,
        report: Dict[str, Any],
    ) -> None:
        shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
        report_filename = f"{frame_type}_report.json"
        report_path = os.path.join(shot_dir, report_filename)
        self._write_json(report_path, report)
        if frame_type == "first_frame":
            summary = {
                "shot_idx": shot_idx,
                "report_path": report_path,
                "clip_similarity": report.get("clip_similarity"),
                "accepted_attempt": report.get("accepted_attempt"),
                "total_attempts": report.get("total_attempts"),
                "reference_frame_path": report.get("reference_frame_path"),
                "clip_threshold": report.get("clip_threshold"),
                "status": report.get("status"),
            }
            self.first_frame_reports.append(summary)

    def _record_video_attempt(self, shot_idx: int, record: Dict[str, Any]) -> None:
        shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
        log_path = os.path.join(shot_dir, "video_generation_log.jsonl")
        self._append_jsonl(log_path, record)
        self.video_generation_reports.append(
            {
                "shot_idx": shot_idx,
                "attempt": record.get("attempt"),
                "status": record.get("status"),
                "reference_count": record.get("reference_count"),
                "task_id": record.get("metadata", {}).get("task_id"),
                "model": record.get("metadata", {}).get("model"),
                "video_path": record.get("video_path"),
            }
        )
        if record.get("metadata"):
            sora_record = {
                "shot_idx": shot_idx,
                "attempt": record.get("attempt"),
                **record["metadata"],
            }
            self._append_jsonl(self.sora_log_path, sora_record)

    def _load_cached_video_logs(self, shot_idx: int) -> None:
        log_path = os.path.join(
            self.working_dir, "shots", f"{shot_idx}", "video_generation_log.jsonl"
        )
        if not os.path.exists(log_path):
            return
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    summary = {
                        "shot_idx": shot_idx,
                        "attempt": payload.get("attempt"),
                        "status": payload.get("status"),
                        "reference_count": payload.get("reference_count"),
                        "task_id": payload.get("metadata", {}).get("task_id"),
                        "model": payload.get("metadata", {}).get("model"),
                        "video_path": payload.get("video_path"),
                    }
                    self.video_generation_reports.append(summary)
        except OSError as exc:
            logging.warning(
                "Failed to load cached video logs for shot %s: %s", shot_idx, exc
            )

    def _build_video_call_summary(self) -> Dict[str, Any]:
        status_counter: Counter = Counter()
        endpoint_counter: Counter = Counter()
        model_counter: Counter = Counter()
        attempts: List[Dict[str, Any]] = []

        for record in self.video_generation_reports:
            status = record.get("status", "unknown")
            status_counter[status] += 1
            metadata = record.get("metadata") or {}
            endpoint = metadata.get("endpoint", "unknown")
            endpoint_counter[endpoint] += 1
            model = metadata.get("model", "unknown")
            if model:
                model_counter[model] += 1

            attempts.append(
                {
                    "shot_idx": record.get("shot_idx"),
                    "attempt": record.get("attempt"),
                    "status": status,
                    "endpoint": endpoint,
                    "model": model,
                    "task_id": metadata.get("task_id"),
                    "request_id": metadata.get("request_id"),
                    "reference_variant": record.get("reference_variant"),
                    "reference_count": record.get("reference_count"),
                }
            )

        return {
            "total_attempts": len(self.video_generation_reports),
            "by_status": dict(status_counter),
            "by_endpoint": dict(endpoint_counter),
            "by_model": dict(model_counter),
            "attempts": attempts,
        }

    async def __call__(
        self,
        script: Any,
        user_requirement: str,
        style: str,
        characters: List[CharacterInScene] = None,
        character_portraits_registry: Optional[
            Dict[str, Dict[str, Dict[str, str]]]
        ] = None,
        storyboard_override: Optional[List[Any]] = None,
        bench_path: Optional[str] = None,
        bench_max_shots: int = 50,
    ):
        self.first_frame_reports = []
        self.video_generation_reports = []
        if bench_path is None:
            raise ValueError(
                "bench_path is required to run Script2VideoPipeline without LLM text generation."
            )

        bench_payload = load_bench_payload(bench_path, max_shots=bench_max_shots)
        script = bench_payload.get("script") or ""
        bench_shots = bench_payload.get("shots") or []
        # Allow caller to further override/partition shots (e.g., per-scene chunks)
        storyboard_override = storyboard_override or bench_shots
        if not storyboard_override:
            raise ValueError("Bench payload must include non-empty shots list.")
        bench_characters: List[CharacterInScene] = []
        for idx, entry in enumerate(bench_payload.get("characters", [])):
            bench_characters.append(
                CharacterInScene(
                    idx=idx,
                    identifier_in_scene=entry.get(
                        "identifier_in_scene", f"Character {idx}"
                    ),
                    is_visible=bool(entry.get("is_visible", True)),
                    static_features=entry.get("static_features", ""),
                    dynamic_features=entry.get("dynamic_features", ""),
                )
            )
        if not bench_characters:
            raise ValueError("Bench payload must include character definitions.")

        bench_storyboard_path = os.path.join(self.working_dir, "bench_storyboard.json")
        with open(bench_storyboard_path, "w", encoding="utf-8") as f:
            json.dump({"shots": storyboard_override}, f, ensure_ascii=False, indent=2)
        bench_script_path = os.path.join(self.working_dir, "bench_script.txt")
        with open(bench_script_path, "w", encoding="utf-8") as f:
            f.write(script)
        bench_characters_path = os.path.join(self.working_dir, "bench_characters.json")
        with open(bench_characters_path, "w", encoding="utf-8") as f:
            json.dump(
                [c.model_dump() for c in bench_characters],
                f,
                ensure_ascii=False,
                indent=2,
            )

        # Use bench-provided characters only; no LLM extraction.
        characters = bench_characters
        characters_path = os.path.join(self.working_dir, "characters.json")
        with open(characters_path, "w", encoding="utf-8") as f:
            json.dump(
                [c.model_dump() for c in characters], f, ensure_ascii=False, indent=4
            )
        print(f"[Bench] Loaded {len(characters)} characters from bench payload.")

        # Initialize character portrait events for bench characters
        for character in characters:
            self.character_portrait_events[character.idx] = asyncio.Event()

        if character_portraits_registry is None:
            character_portraits_registry_path = os.path.join(
                self.working_dir, "character_portraits_registry.json"
            )
            if os.path.exists(character_portraits_registry_path):
                with open(
                    character_portraits_registry_path, "r", encoding="utf-8"
                ) as f:
                    character_portraits_registry = json.load(f)
                print(
                    f"[Cache] Loaded {len(character_portraits_registry)} character portraits from existing file."
                )
            else:
                print("[Stage] Generating character portraits...")
                character_portraits_registry = await self.generate_character_portraits(
                    characters=characters,
                    character_portraits_registry=None,
                    style=style,
                )

                with open(
                    character_portraits_registry_path, "w", encoding="utf-8"
                ) as f:
                    json.dump(
                        character_portraits_registry, f, ensure_ascii=False, indent=4
                    )
                print(
                    f"[Stage] Generated {len(character_portraits_registry)} character portraits and saved to {character_portraits_registry_path}."
                )

        # design shots (or use override from orchestrator)
        if storyboard_override is not None:
            storyboard = self._normalize_storyboard_override(storyboard_override)
            if storyboard:
                print(
                    f"[Camel] Using orchestrator storyboard override with {len(storyboard)} shots."
                )
            else:
                print(
                    "[Camel] Orchestrator storyboard override empty; falling back to normal storyboard."
                )
        else:
            storyboard = []

        if not storyboard:
            storyboard = await self.design_storyboard(
                script=script,
                characters=characters,
                user_requirement=user_requirement,
            )

        # decompose visual descriptions of shots
        shot_descriptions = await self.decompose_visual_descriptions(
            shot_brief_descriptions=storyboard,
            characters=characters,
        )

        # construct camera tree
        camera_tree = await self.construct_camera_tree(
            shot_descriptions=shot_descriptions,
        )

        priority_shot_idxs = [
            camera.parent_cam_idx
            for camera in camera_tree
            if camera.parent_cam_idx is not None
        ]
        tasks = [
            self.generate_frames_for_single_camera(
                camera=camera,
                shot_descriptions=shot_descriptions,
                characters=characters,
                character_portraits_registry=character_portraits_registry,
                priority_shot_idxs=priority_shot_idxs,
            )
            for camera in camera_tree
        ]

        video_tasks = [
            self.generate_video_for_single_shot(
                shot_description=shot_description,
            )
            for shot_description in shot_descriptions
        ]
        tasks.extend(video_tasks)
        await asyncio.gather(*tasks)

        final_video_path = os.path.join(self.working_dir, "final_video.mp4")
        if os.path.exists(final_video_path):
            print("[Cache] Skipped concatenating videos, already exists.")
        else:
            print("[Stage] Starting concatenating videos...")
            video_clips = []
            final_video = None
            try:
                # Target resolution for all videos (same as Sora)
                TARGET_RESOLUTION = (1280, 720)

                for shot_description in shot_descriptions:
                    clip_path = os.path.join(
                        self.working_dir,
                        "shots",
                        f"{shot_description.idx}",
                        "video.mp4",
                    )
                    if not self._validate_video_file(clip_path):
                        raise RuntimeError(
                            f"Video clip {clip_path} is missing or invalid prior to concatenation."
                        )

                    clip = VideoFileClip(clip_path)

                    # Ensure all clips have the same resolution
                    if clip.size != TARGET_RESOLUTION:
                        logging.warning(
                            f"Shot {shot_description.idx} has resolution {clip.size}, resizing to {TARGET_RESOLUTION}"
                        )
                        # MoviePy 2.x: use clip.resized() with new_size parameter
                        clip = clip.resized(new_size=TARGET_RESOLUTION)

                    video_clips.append(clip)

                if not video_clips:
                    raise RuntimeError(
                        "No video clips were generated for concatenation."
                    )

                print(
                    f"[Concatenate] Concatenating {len(video_clips)} clips with resolution {TARGET_RESOLUTION}"
                )
                final_video = concatenate_videoclips(video_clips)
                temp_audio_path = final_video_path + ".temp_audio.mp3"
                self._safe_remove(temp_audio_path)
                final_video.write_videofile(
                    final_video_path,
                    temp_audiofile=temp_audio_path,
                    remove_temp=False,
                )
                self._safe_remove(temp_audio_path)
            finally:
                for clip in video_clips:
                    try:
                        clip.close()
                    except Exception:
                        pass
                if final_video is not None:
                    try:
                        final_video.close()
                    except Exception:
                        pass
            print(f"[Stage] Concatenated videos, saved to {final_video_path}.")

        return {
            "final_video_path": final_video_path,
            "first_frame_reports": list(self.first_frame_reports),
            "video_generation_reports": list(self.video_generation_reports),
            "video_call_summary": self._build_video_call_summary(),
        }

    async def generate_frames_for_single_camera(
        self,
        camera: Camera,
        shot_descriptions: List[ShotDescription],
        characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
        priority_shot_idxs: List[int],
    ):
        # 1. generate the first_frame of the first shot of the camera
        first_shot_idx = camera.active_shot_idxs[0]
        first_shot_ff_path = os.path.join(
            self.working_dir, "shots", f"{first_shot_idx}", "first_frame.png"
        )
        reference_path_for_report: Optional[str] = None

        if os.path.exists(first_shot_ff_path):
            print(
                f"[Cache] Skipped generating first_frame for shot {first_shot_idx}, already exists."
            )
            self.frame_events[first_shot_idx]["first_frame"].set()
            self._load_cached_first_frame_report(first_shot_idx)

        else:
            print(
                f"[Stage] Starting first_frame generation for shot {first_shot_idx}..."
            )
            available_image_path_and_text_pairs = []

            for character_idx in shot_descriptions[first_shot_idx].ff_vis_char_idxs:
                identifier_in_scene = characters[character_idx].identifier_in_scene
                registry_item = character_portraits_registry[identifier_in_scene]
                for view, item in registry_item.items():
                    image_path = item["path"]
                    if not os.path.exists(image_path):
                        logging.warning(
                            "Skipping missing portrait reference for %s (%s) when preparing first frame for shot %s.",
                            identifier_in_scene,
                            view,
                            first_shot_idx,
                        )
                        continue
                    available_image_path_and_text_pairs.append(
                        (image_path, item["description"])
                    )

            # generate the first_frame based on the shot_description.ff_desc
            if camera.parent_shot_idx is not None:
                # generate the first_frame based on the transition video
                parent_shot_idx = camera.parent_shot_idx
                await self.frame_events[parent_shot_idx]["first_frame"].wait()
                parent_shot_ff_path = os.path.join(
                    self.working_dir, "shots", f"{parent_shot_idx}", "first_frame.png"
                )
                transition_video_path = os.path.join(
                    self.working_dir,
                    "shots",
                    f"{first_shot_idx}",
                    f"transition_video_from_shot_{parent_shot_idx}.mp4",
                )

                transition_video_ready = os.path.exists(transition_video_path)
                if transition_video_ready:
                    print(
                        f"[Cache] Skipped generating transition video for shot {first_shot_idx} from shot {parent_shot_idx}, already exists."
                    )
                else:
                    print(
                        f"[Stage] Starting transition video generation for shot {first_shot_idx} from shot {parent_shot_idx}..."
                    )
                    transition_video_output = (
                        await self.camera_image_generator.generate_transition_video(
                            first_shot_visual_desc=shot_descriptions[
                                parent_shot_idx
                            ].visual_desc,
                            second_shot_visual_desc=shot_descriptions[
                                first_shot_idx
                            ].visual_desc,
                            first_shot_ff_path=parent_shot_ff_path,
                        )
                    )
                    if transition_video_output is not None:
                        try:
                            transition_video_output.save(transition_video_path)
                            transition_video_ready = True
                            print(
                                f"[Stage] Generated transition video for shot {first_shot_idx} from shot {parent_shot_idx}, saved to {transition_video_path}."
                            )
                        except Exception as exc:
                            logging.error(
                                f"[Pipeline] Failed to save transition video for shot {first_shot_idx}: {exc}"
                            )
                            print(
                                f"[Fallback] Transition video download failed for shot {first_shot_idx}; reusing parent frame as reference."
                            )
                            transition_video_ready = False
                    else:
                        print(
                            f"[Fallback] Transition video for shot {first_shot_idx} from shot {parent_shot_idx} unavailable; reusing parent frame as reference."
                        )

                new_camera_image_path = os.path.join(
                    self.working_dir,
                    "shots",
                    f"{first_shot_idx}",
                    f"new_camera_{camera.idx}.png",
                )
                if os.path.exists(new_camera_image_path):
                    print(
                        f"[Cache] Skipped generating new camera image for shot {first_shot_idx}, already exists."
                    )
                else:
                    if transition_video_ready:
                        print(
                            f"[Stage] Starting new camera image generation for shot {first_shot_idx}..."
                        )
                        new_camera_image = (
                            self.camera_image_generator.get_new_camera_image(
                                transition_video_path
                            )
                        )
                        new_camera_image.save(new_camera_image_path)
                        print(
                            f"[Stage] Generated new camera image for shot {first_shot_idx} (not completed), saved to {new_camera_image_path}."
                        )
                    else:
                        camel_image = (
                            self.camera_image_generator.generate_camel_camera_image(
                                shot_descriptions[parent_shot_idx],
                                shot_descriptions[first_shot_idx],
                                new_camera_image_path,
                            )
                        )
                        if camel_image:
                            camel_image.save(new_camera_image_path)
                            print(
                                f"[Camel] Synthesized new camera image for shot {first_shot_idx}, saved to {new_camera_image_path}."
                            )
                        else:
                            shutil.copy(parent_shot_ff_path, new_camera_image_path)
                            print(
                                f"[Fallback] Copied parent first frame as new camera image for shot {first_shot_idx}."
                            )
                reference_path_for_report = new_camera_image_path
                available_image_path_and_text_pairs.append(
                    (
                        new_camera_image_path,
                        f"The composition and background are correct but some elements may be wrong. The wrong elements should be replaced.\nWrong elements: {camera.missing_info}.\nYou must select this image as the main reference and replace the characters in the image with the provided character portraits. Don't change the background.",
                    )
                )

            # If the sub-shot is missing information, select reference image to generate
            if camera.parent_shot_idx is None or camera.missing_info is not None:
                ff_selector_output_path = os.path.join(
                    self.working_dir,
                    "shots",
                    f"{first_shot_idx}",
                    "first_frame_selector_output.json",
                )
                if os.path.exists(ff_selector_output_path):
                    with open(ff_selector_output_path, "r", encoding="utf-8") as f:
                        ff_selector_output = json.load(f)
                    print(
                        f"[Cache] Loaded existing reference image selection and prompt for first_frame of shot {first_shot_idx} from {ff_selector_output_path}."
                    )
                else:
                    selector_output = None
                    society_selector_path = os.path.join(
                        self.working_dir,
                        "shots",
                        f"{first_shot_idx}",
                        "first_frame_society.json",
                    )
                    if self.use_camel_reference_society:
                        candidate_payload = [
                            {"index": idx, "text": text}
                            for idx, (_, text) in enumerate(
                                available_image_path_and_text_pairs
                            )
                        ]
                        if candidate_payload and not os.path.exists(
                            society_selector_path
                        ):
                            run_camel_reference_society(
                                shot_idx=first_shot_idx,
                                frame_type="first_frame",
                                frame_description=shot_descriptions[
                                    first_shot_idx
                                ].ff_desc,
                                candidates=candidate_payload,
                                output_path=Path(society_selector_path),
                            )
                    if self.use_camel_reference_society and os.path.exists(
                        society_selector_path
                    ):
                        try:
                            with open(
                                society_selector_path, "r", encoding="utf-8"
                            ) as f:
                                society_payload = json.load(f)
                            selected_pairs = []
                            for idx in society_payload.get("reference_indices", []):
                                if 0 <= idx < len(available_image_path_and_text_pairs):
                                    selected_pairs.append(
                                        available_image_path_and_text_pairs[idx]
                                    )
                            if selected_pairs:
                                selector_output = {
                                    "reference_image_path_and_text_pairs": selected_pairs,
                                    "text_prompt": society_payload.get(
                                        "text_prompt",
                                        shot_descriptions[first_shot_idx].ff_desc,
                                    ),
                                }
                                print(
                                    f"[Camel] Loaded reference selection from society for shot {first_shot_idx} first_frame."
                                )
                        except (OSError, json.JSONDecodeError):
                            selector_output = None
                    if selector_output is None:
                        camel_selector_output = self._structured_reference_selection(
                            first_shot_idx,
                            "first_frame",
                            shot_descriptions[first_shot_idx].ff_desc,
                            available_image_path_and_text_pairs,
                        )
                        if camel_selector_output:
                            selector_output = camel_selector_output
                            print(
                                f"[Camel] Auto-selected reference hints for first_frame of shot {first_shot_idx}."
                            )
                            self.model_call_logger.camel_bypass(
                                "reference_image_selector.first_frame",
                                metadata={"shot_idx": first_shot_idx},
                            )
                        else:
                            print(
                                f"[Stage] Selecting reference images and generating prompt for first_frame of shot {first_shot_idx}..."
                            )
                            call_id = self.model_call_logger.start(
                                "reference_image_selector.first_frame",
                                metadata={"shot_idx": first_shot_idx},
                            )
                            try:
                                selector_output = await self.reference_image_selector.select_reference_images_and_generate_prompt(
                                    available_image_path_and_text_pairs=available_image_path_and_text_pairs,
                                    frame_description=shot_descriptions[
                                        first_shot_idx
                                    ].ff_desc,
                                )
                            except Exception:
                                self.model_call_logger.end(call_id, status="failed")
                                raise
                            else:
                                self.model_call_logger.end(
                                    call_id, metadata={"shot_idx": first_shot_idx}
                                )
                    ff_selector_output = selector_output
                    with open(ff_selector_output_path, "w", encoding="utf-8") as f:
                        json.dump(ff_selector_output, f, ensure_ascii=False, indent=4)

                    print(
                        f"[Stage] Saved reference selection for first_frame of shot {first_shot_idx} to {ff_selector_output_path}."
                    )

                reference_image_path_and_text_pairs, prompt = (
                    ff_selector_output["reference_image_path_and_text_pairs"],
                    ff_selector_output["text_prompt"],
                )
                prefix_prompt = ""
                for i, (image_path, text) in enumerate(
                    reference_image_path_and_text_pairs
                ):
                    prefix_prompt += f"Image {i}: {text}\n"
                prompt = f"{prefix_prompt}\n{prompt}"
                reference_image_paths = [
                    item[0] for item in reference_image_path_and_text_pairs
                ]
                ff_image: ImageOutput = (
                    await self.image_generator.generate_single_image(
                        prompt=prompt,
                        reference_image_paths=reference_image_paths,
                        size="1600x900",
                    )
                )
                ff_image.save(first_shot_ff_path)
                self.frame_events[first_shot_idx]["first_frame"].set()
                print(
                    f"[Stage] Generated first_frame for shot {first_shot_idx}, saved to {first_shot_ff_path}."
                )
            else:
                shutil.copy(new_camera_image_path, first_shot_ff_path)
                self.frame_events[first_shot_idx]["first_frame"].set()
                print(
                    f"[Stage] Generated first_frame for shot {first_shot_idx}, saved to {first_shot_ff_path}."
                )
                # When directly copying, update reference to parent's first frame for proper CLIP comparison
                if camera.parent_shot_idx is not None:
                    reference_path_for_report = parent_shot_ff_path

        clip_sim = None
        llm_decision = None
        adaptive_threshold = self.clip_similarity_threshold  # Default threshold

        if reference_path_for_report:
            # Calculate adaptive CLIP threshold based on camera angle change
            adaptive_threshold = self._get_adaptive_clip_threshold(
                current_shot_idx=first_shot_idx,
                parent_shot_idx=camera.parent_shot_idx,
                shot_descriptions=shot_descriptions,
            )

            clip_sim = clip_image_similarity(
                reference_path_for_report, first_shot_ff_path
            )

            if clip_sim is not None:
                print(
                    f"[CLIP Check] Shot {first_shot_idx}: score={clip_sim:.4f}, adaptive_threshold={adaptive_threshold:.4f}"
                )

        status = "accepted"
        if clip_sim is not None and clip_sim < adaptive_threshold:
            if self.llm_review_enabled:
                llm_decision = self._llm_review_images(
                    reference_path_for_report, first_shot_ff_path, clip_sim
                )
                if not llm_decision.get("accepted"):
                    status = "llm_rejected"
                else:
                    status = "llm_accepted"
            else:
                status = "llm_review_required"
        report = {
            "shot_idx": first_shot_idx,
            "frame_type": "first_frame",
            "accepted_attempt": 1,
            "total_attempts": 1,
            "clip_similarity": clip_sim,
            "clip_threshold": adaptive_threshold if clip_sim is not None else None,
            "base_clip_threshold": self.clip_similarity_threshold,
            "reference_frame_path": reference_path_for_report,
            "reference_signature_available": clip_sim is not None,
            "status": status,
            "llm_decision": llm_decision,
            "timestamp": time.time(),
            "image_path": first_shot_ff_path,
        }
        self._record_first_frame_report(first_shot_idx, "first_frame", report)

        # 2. generate the following frames of the camera
        priority_tasks = []
        normal_tasks = []

        if shot_descriptions[first_shot_idx].variation_type in ["medium", "large"]:
            task = self.generate_frame_for_single_shot(
                shot_idx=first_shot_idx,
                frame_type="last_frame",
                first_shot_ff_path_and_text_pair=(
                    first_shot_ff_path,
                    shot_descriptions[first_shot_idx].ff_desc,
                ),
                frame_desc=shot_descriptions[first_shot_idx].lf_desc,
                visible_characters=[
                    characters[idx]
                    for idx in shot_descriptions[first_shot_idx].lf_vis_char_idxs
                ],
                character_portraits_registry=character_portraits_registry,
            )
            normal_tasks.append(task)

        for shot_idx in camera.active_shot_idxs[1:]:
            first_frame_task = self.generate_frame_for_single_shot(
                shot_idx=shot_idx,
                frame_type="first_frame",
                first_shot_ff_path_and_text_pair=(
                    first_shot_ff_path,
                    shot_descriptions[first_shot_idx].ff_desc,
                ),
                frame_desc=shot_descriptions[shot_idx].ff_desc,
                visible_characters=[
                    characters[idx]
                    for idx in shot_descriptions[shot_idx].ff_vis_char_idxs
                ],
                character_portraits_registry=character_portraits_registry,
            )
            if shot_idx in priority_shot_idxs:
                priority_tasks.append(first_frame_task)
            else:
                normal_tasks.append(first_frame_task)

            if shot_descriptions[shot_idx].variation_type in ["medium", "large"]:
                last_frame_task = self.generate_frame_for_single_shot(
                    shot_idx=shot_idx,
                    frame_type="last_frame",
                    first_shot_ff_path_and_text_pair=(
                        first_shot_ff_path,
                        shot_descriptions[first_shot_idx].ff_desc,
                    ),
                    frame_desc=shot_descriptions[shot_idx].lf_desc,
                    visible_characters=[
                        characters[idx]
                        for idx in shot_descriptions[shot_idx].lf_vis_char_idxs
                    ],
                    character_portraits_registry=character_portraits_registry,
                )
                normal_tasks.append(last_frame_task)

        await asyncio.gather(*priority_tasks)
        await asyncio.gather(*normal_tasks)

    async def generate_video_for_single_shot(
        self,
        shot_description: ShotDescription,
    ):
        shot_idx = shot_description.idx
        video_path = os.path.join(self.working_dir, "shots", f"{shot_idx}", "video.mp4")
        if os.path.exists(video_path):
            if self._validate_video_file(video_path):
                print(
                    f"[Cache] Skipped generating video for shot {shot_idx}, already exists."
                )
                self._load_cached_video_logs(shot_idx)
                return
            logging.warning(
                "Existing video for shot %s failed validation; regenerating.",
                shot_idx,
            )
            self._safe_remove(video_path)

        await self.frame_events[shot_idx]["first_frame"].wait()
        if shot_description.variation_type in ["medium", "large"]:
            await self.frame_events[shot_idx]["last_frame"].wait()

        frame_paths = [
            os.path.join(self.working_dir, "shots", f"{shot_idx}", "first_frame.png"),
        ]
        if shot_description.variation_type in ["medium", "large"]:
            frame_paths.append(
                os.path.join(self.working_dir, "shots", f"{shot_idx}", "last_frame.png")
            )

        # Build enhanced prompt for Sora2 (utilizing its strong text understanding)
        enhanced_prompt_parts = []

        # Part 1: First Frame - STRICT CONSTRAINT (most important for consistency)
        enhanced_prompt_parts.append("=== FIRST FRAME (STRICT CONSTRAINT) ===")
        enhanced_prompt_parts.append(shot_description.ff_desc)
        enhanced_prompt_parts.append("")

        # Part 2: Motion and Action
        enhanced_prompt_parts.append("=== MOTION AND ACTION ===")
        enhanced_prompt_parts.append(shot_description.motion_desc)
        enhanced_prompt_parts.append("")

        # Part 3: Overall Visual Style and Context
        if (
            shot_description.visual_desc
            and shot_description.visual_desc != shot_description.motion_desc
        ):
            enhanced_prompt_parts.append("=== VISUAL STYLE AND CONTEXT ===")
            enhanced_prompt_parts.append(shot_description.visual_desc)
            enhanced_prompt_parts.append("")

        # Part 4: End Frame Target (for medium/large variation shots)
        if (
            shot_description.variation_type in ["medium", "large"]
            and shot_description.lf_desc
        ):
            enhanced_prompt_parts.append("=== END FRAME TARGET ===")
            enhanced_prompt_parts.append(shot_description.lf_desc)
            enhanced_prompt_parts.append("")

        # Part 5: Technical Requirements
        enhanced_prompt_parts.append("=== REQUIREMENTS ===")
        enhanced_prompt_parts.append(
            "- Begin EXACTLY as described in the first frame above"
        )
        enhanced_prompt_parts.append(
            "- Maintain character positions, expressions, and scene composition from the reference image"
        )
        enhanced_prompt_parts.append(
            "- Ensure smooth, natural transitions and realistic motion"
        )
        enhanced_prompt_parts.append(
            "- Keep consistent lighting, atmosphere, and visual style throughout"
        )
        enhanced_prompt_parts.append(
            f"- Video duration: {getattr(self.video_generator, 'duration', 10)} seconds"
        )

        enhanced_prompt = "\n".join(enhanced_prompt_parts)

        print(f"Starting video generation for shot {shot_idx}...")
        print(f"[Enhanced Prompt Length: {len(enhanced_prompt)} chars]")

        reference_sets = [frame_paths]
        if frame_paths:
            reference_sets.append([])

        last_error: Optional[Exception] = None
        content_similarity_retry_count = 0
        max_content_similarity_retries = (
            3  # Max attempts to regenerate image for content similarity
        )

        for attempt in range(1, self.max_video_attempts + 1):
            abort_attempt = False
            for refs in reference_sets:
                reference_variant = "frames" if refs else "prompt_only"
                record: Dict[str, Any] = {
                    "shot_idx": shot_idx,
                    "attempt": attempt,
                    "reference_count": len(refs),
                    "reference_variant": reference_variant,
                    "prompt": enhanced_prompt,  # Use enhanced prompt
                    "status": "pending",
                    "timestamp": time.time(),
                }
                start_time = time.perf_counter()
                metadata: Dict[str, Any] = {}
                try:
                    video_output = await self.video_generator.generate_single_video(
                        prompt=enhanced_prompt,  # Use enhanced prompt
                        reference_image_paths=refs,
                    )
                    metadata = getattr(video_output, "metadata", {}) or {}
                    video_output.save(video_path)
                except Exception as exc:
                    metadata = (
                        getattr(exc, "metadata", {}) if hasattr(exc, "metadata") else {}
                    )
                    error_message = str(exc)

                    # Check if this is a content similarity error
                    is_similarity_error = self._is_content_similarity_error(
                        error_message
                    )
                    allow_fallback = refs and "unsafe" in error_message.lower()

                    record.update(
                        {
                            "status": "error",
                            "error": error_message,
                            "duration_sec": time.perf_counter() - start_time,
                            "metadata": metadata,
                            "is_similarity_error": is_similarity_error,
                        }
                    )
                    self._record_video_attempt(shot_idx, record)
                    last_error = exc

                    # Handle content similarity error by regenerating first_frame
                    if (
                        is_similarity_error
                        and content_similarity_retry_count
                        < max_content_similarity_retries
                    ):
                        content_similarity_retry_count += 1
                        logging.warning(
                            f"[Content Similarity] Shot {shot_idx} rejected due to content similarity (attempt {content_similarity_retry_count}/{max_content_similarity_retries}). "
                            "Regenerating first_frame with modified prompt..."
                        )
                        print(
                            f"⚠️  [Content Similarity] Shot {shot_idx} violated similarity rules."
                        )
                        print(
                            f"   Regenerating first_frame with style variations (retry {content_similarity_retry_count}/{max_content_similarity_retries})..."
                        )

                        try:
                            # Get original first_frame prompt from shot description
                            original_ff_prompt = shot_description.ff_desc

                            # Modify prompt to make it more unique
                            modified_ff_prompt = self._modify_prompt_for_uniqueness(
                                original_ff_prompt,
                                retry_level=content_similarity_retry_count,
                            )

                            # Regenerate first_frame with modified prompt
                            first_frame_path = os.path.join(
                                self.working_dir,
                                "shots",
                                f"{shot_idx}",
                                "first_frame.png",
                            )

                            # Backup original first_frame
                            backup_path = first_frame_path.replace(
                                ".png", f"_backup_{content_similarity_retry_count}.png"
                            )
                            if os.path.exists(first_frame_path):
                                shutil.copy2(first_frame_path, backup_path)
                                logging.info(
                                    f"[Content Similarity] Backed up original first_frame to {backup_path}"
                                )

                            # Generate new first_frame
                            from tools.image_generator.base import ImageOutput

                            new_ff_image: ImageOutput = await self.image_generator.generate_single_image(
                                prompt=modified_ff_prompt,
                                reference_image_paths=[],  # No reference to increase uniqueness
                            )
                            new_ff_image.save(first_frame_path)

                            # Mark this as a style-modified frame (for CLIP threshold adjustment)
                            # Store the retry level in the shot directory for later CLIP checks
                            import json

                            style_marker_path = first_frame_path.replace(
                                ".png", "_style_modified.json"
                            )
                            with open(style_marker_path, "w") as f:
                                json.dump(
                                    {
                                        "style_modified": True,
                                        "retry_level": content_similarity_retry_count,
                                        "timestamp": time.time(),
                                    },
                                    f,
                                )

                            logging.info(
                                f"[Content Similarity] Regenerated first_frame for shot {shot_idx} with modified prompt"
                            )
                            print(
                                "✓ [Content Similarity] New first_frame generated with style variations"
                            )

                            # Update frame_paths with new image
                            new_frame_paths = [first_frame_path]
                            if shot_description.variation_type in ["medium", "large"]:
                                new_frame_paths.append(
                                    os.path.join(
                                        self.working_dir,
                                        "shots",
                                        f"{shot_idx}",
                                        "last_frame.png",
                                    )
                                )

                            # Immediately retry with new image
                            print(
                                "🔄 [Content Similarity] Retrying video generation with new image..."
                            )
                            retry_record: Dict[str, Any] = {
                                "shot_idx": shot_idx,
                                "attempt": f"{attempt}_similarity_retry_{content_similarity_retry_count}",
                                "reference_count": len(new_frame_paths),
                                "reference_variant": "frames_regenerated",
                                "prompt": enhanced_prompt,
                                "status": "pending",
                                "timestamp": time.time(),
                            }
                            retry_start_time = time.perf_counter()

                            try:
                                video_output = (
                                    await self.video_generator.generate_single_video(
                                        prompt=enhanced_prompt,
                                        reference_image_paths=new_frame_paths,
                                    )
                                )
                                metadata = getattr(video_output, "metadata", {}) or {}
                                video_output.save(video_path)

                                # Success! Validate and return
                                file_size = (
                                    os.path.getsize(video_path)
                                    if os.path.exists(video_path)
                                    else None
                                )
                                is_valid = self._validate_video_file(video_path)
                                retry_record.update(
                                    {
                                        "status": "success"
                                        if is_valid
                                        else "validation_failed",
                                        "duration_sec": time.perf_counter()
                                        - retry_start_time,
                                        "file_size": file_size,
                                        "metadata": metadata,
                                        "video_path": video_path if is_valid else None,
                                    }
                                )
                                self._record_video_attempt(shot_idx, retry_record)

                                if is_valid:
                                    print(
                                        "✅ [Content Similarity] Successfully generated video with regenerated image!"
                                    )
                                    return
                                else:
                                    logging.warning(
                                        "[Content Similarity] Video validation failed after regenerating image"
                                    )
                                    self._safe_remove(video_path)

                            except Exception as retry_exc:
                                retry_error_message = str(retry_exc)
                                is_still_similarity_error = (
                                    self._is_content_similarity_error(
                                        retry_error_message
                                    )
                                )

                                retry_record.update(
                                    {
                                        "status": "error",
                                        "error": retry_error_message,
                                        "duration_sec": time.perf_counter()
                                        - retry_start_time,
                                        "is_similarity_error": is_still_similarity_error,
                                    }
                                )
                                self._record_video_attempt(shot_idx, retry_record)

                                if is_still_similarity_error:
                                    print(
                                        f"⚠️  [Content Similarity] Still failed with similarity error after retry {content_similarity_retry_count}"
                                    )
                                    # Continue to outer loop to try next similarity retry
                                    abort_attempt = False
                                    break
                                else:
                                    # Different error, fall through to normal handling
                                    logging.warning(
                                        f"[Content Similarity] Retry failed with different error: {retry_error_message}"
                                    )
                                    abort_attempt = True
                                    break

                            # If we get here and video was validated but failed, continue to next attempt
                            if not abort_attempt:
                                break

                        except Exception as regen_exc:
                            logging.error(
                                f"[Content Similarity] Failed to regenerate first_frame: {regen_exc}"
                            )
                            print(
                                f"❌ [Content Similarity] Failed to regenerate image: {regen_exc}"
                            )
                            # Fall through to normal error handling
                            abort_attempt = True
                            break

                    if allow_fallback:
                        logging.warning(
                            "Video generation for shot %s was rejected due to safety filters; retrying without reference frames.",
                            shot_idx,
                        )
                        continue
                    abort_attempt = True
                    break

                file_size = (
                    os.path.getsize(video_path) if os.path.exists(video_path) else None
                )
                is_valid = self._validate_video_file(video_path)
                record.update(
                    {
                        "status": "success" if is_valid else "retry",
                        "duration_sec": time.perf_counter() - start_time,
                        "file_size": file_size,
                        "metadata": metadata,
                        "video_path": video_path if is_valid else None,
                    }
                )
                self._record_video_attempt(shot_idx, record)
                if is_valid:
                    return

                logging.warning(
                    "Generated video for shot %s failed validation on attempt %s.",
                    shot_idx,
                    attempt,
                )
                self._safe_remove(video_path)
                last_error = RuntimeError(
                    f"Generated video for shot {shot_idx} failed validation."
                )
                abort_attempt = True
                break

            if not abort_attempt:
                break

            if attempt < self.max_video_attempts:
                logging.warning(
                    "Video generation for shot %s did not produce a valid clip on attempt %s; retrying after short wait.",
                    shot_idx,
                    attempt,
                )
                await asyncio.sleep(2)

        # Generate placeholder video with timeout protection
        try:
            logging.info(
                f"[Placeholder] Starting placeholder video generation for shot {shot_idx} with timeout of 120 seconds..."
            )
            # Run in thread pool to avoid blocking event loop, with timeout
            placeholder_success = await asyncio.wait_for(
                asyncio.to_thread(
                    self._generate_placeholder_video, frame_paths, video_path
                ),
                timeout=120.0,  # 2 minutes timeout for placeholder generation
            )

            if placeholder_success:
                logging.warning(
                    "Shot %s fell back to placeholder video due to repeated Sora failures.",
                    shot_idx,
                )
                placeholder_record = {
                    "shot_idx": shot_idx,
                    "attempt": self.max_video_attempts + 1,
                    "reference_count": len(frame_paths),
                    "reference_variant": "placeholder",
                    "status": "placeholder",
                    "video_path": video_path,
                    "metadata": {
                        "note": "placeholder_video",
                        "endpoint": "placeholder",
                    },
                    "timestamp": time.time(),
                }
                self._record_video_attempt(shot_idx, placeholder_record)
                return
            else:
                logging.error(
                    f"[Placeholder] Failed to generate placeholder video for shot {shot_idx}"
                )
        except asyncio.TimeoutError:
            logging.error(
                f"[Placeholder] Placeholder video generation for shot {shot_idx} timed out after 120 seconds!"
            )
            # Clean up any partial file
            self._safe_remove(video_path)
        except Exception as e:
            logging.error(
                f"[Placeholder] Unexpected error generating placeholder for shot {shot_idx}: {e}"
            )
            import traceback

            traceback.print_exc()

        raise (
            last_error
            if last_error
            else RuntimeError("Video generation failed without additional error info")
        )

    async def generate_frame_for_single_shot(
        self,
        shot_idx: int,
        frame_type: Literal["first_frame", "last_frame"],
        first_shot_ff_path_and_text_pair: Tuple[str, str],
        frame_desc: str,
        visible_characters: List[CharacterInScene],
        character_portraits_registry: Dict[str, Dict[str, Dict[str, str]]],
    ) -> str:
        frame_image_path = os.path.join(
            self.working_dir, "shots", f"{shot_idx}", f"{frame_type}.png"
        )

        if os.path.exists(frame_image_path):
            print(
                f"[Cache] Skipped generating {frame_type} for shot {shot_idx}, already exists."
            )
            if frame_type == "first_frame":
                self._load_cached_first_frame_report(shot_idx)

        else:
            print(f"[Stage] Starting {frame_type} generation for shot {shot_idx}...")
            available_image_path_and_text_pairs = []
            for visible_character in visible_characters:
                identifier_in_scene = visible_character.identifier_in_scene
                registry_item = character_portraits_registry[identifier_in_scene]
                for view, item in registry_item.items():
                    image_path = item["path"]
                    if not os.path.exists(image_path):
                        logging.warning(
                            "Skipping missing portrait reference for %s (%s) when building %s frame for shot %s.",
                            identifier_in_scene,
                            view,
                            frame_type,
                            shot_idx,
                        )
                        continue
                    available_image_path_and_text_pairs.append(
                        (image_path, item["description"])
                    )

            reference_ff_path, reference_ff_desc = first_shot_ff_path_and_text_pair
            if os.path.exists(reference_ff_path):
                available_image_path_and_text_pairs.append(
                    first_shot_ff_path_and_text_pair
                )
            else:
                logging.warning(
                    "Skipping missing parent first frame reference %s when building %s frame for shot %s.",
                    reference_ff_path,
                    frame_type,
                    shot_idx,
                )

            selector_output_path = os.path.join(
                self.working_dir,
                "shots",
                f"{shot_idx}",
                f"{frame_type}_selector_output.json",
            )
            if os.path.exists(selector_output_path):
                with open(selector_output_path, "r", encoding="utf-8") as f:
                    selector_output = json.load(f)
                print(
                    f"[Cache] Loaded existing reference image selection and prompt for {frame_type} frame of shot {shot_idx} from {selector_output_path}."
                )
            else:
                selector_output = self._structured_reference_selection(
                    shot_idx,
                    frame_type,
                    frame_desc,
                    available_image_path_and_text_pairs,
                )
                used_camel = selector_output is not None
                if not selector_output:
                    society_selector_path = os.path.join(
                        self.working_dir,
                        "shots",
                        f"{shot_idx}",
                        f"{frame_type}_society.json",
                    )
                    if self.use_camel_reference_society:
                        candidate_payload = [
                            {"index": idx, "text": text}
                            for idx, (_, text) in enumerate(
                                available_image_path_and_text_pairs
                            )
                        ]
                        if candidate_payload and not os.path.exists(
                            society_selector_path
                        ):
                            run_camel_reference_society(
                                shot_idx=shot_idx,
                                frame_type=frame_type,
                                frame_description=frame_desc,
                                candidates=candidate_payload,
                                output_path=Path(society_selector_path),
                            )
                    if self.use_camel_reference_society and os.path.exists(
                        society_selector_path
                    ):
                        try:
                            with open(
                                society_selector_path, "r", encoding="utf-8"
                            ) as f:
                                society_payload = json.load(f)
                            selected_pairs = []
                            for idx in society_payload.get("reference_indices", []):
                                if 0 <= idx < len(available_image_path_and_text_pairs):
                                    selected_pairs.append(
                                        available_image_path_and_text_pairs[idx]
                                    )
                            if selected_pairs:
                                selector_output = {
                                    "reference_image_path_and_text_pairs": selected_pairs,
                                    "text_prompt": society_payload.get(
                                        "text_prompt", frame_desc
                                    ),
                                }
                                used_camel = True
                                print(
                                    f"[Camel] Loaded reference selection from society for shot {shot_idx} {frame_type}."
                                )
                        except (OSError, json.JSONDecodeError):
                            selector_output = None
                            used_camel = False
                    if not selector_output:
                        print(
                            f"[Stage] Selecting reference images and generating prompt for {frame_type} frame of shot {shot_idx}..."
                        )
                        call_id = self.model_call_logger.start(
                            f"reference_image_selector.{frame_type}",
                            metadata={"shot_idx": shot_idx},
                        )
                        try:
                            selector_output = await self.reference_image_selector.select_reference_images_and_generate_prompt(
                                available_image_path_and_text_pairs=available_image_path_and_text_pairs,
                                frame_description=frame_desc,
                            )
                        except Exception:
                            self.model_call_logger.end(call_id, status="failed")
                            raise
                        else:
                            self.model_call_logger.end(
                                call_id, metadata={"shot_idx": shot_idx}
                            )
                else:
                    print(
                        f"[Camel] Auto-selected reference hints for shot {shot_idx} {frame_type}."
                    )
                    self.model_call_logger.camel_bypass(
                        f"reference_image_selector.{frame_type}",
                        metadata={"shot_idx": shot_idx},
                    )
                with open(selector_output_path, "w", encoding="utf-8") as f:
                    json.dump(selector_output, f, ensure_ascii=False, indent=4)
                if used_camel:
                    print(
                        f"[Camel] Saved reference instructions for shot {shot_idx} {frame_type} at {selector_output_path}."
                    )
                else:
                    print(
                        f"[Stage] Selected reference images and generated prompt for {frame_type} frame of shot {shot_idx}, saved to {selector_output_path}."
                    )

            reference_image_path_and_text_pairs = selector_output[
                "reference_image_path_and_text_pairs"
            ]
            filtered_pairs = []
            for image_path, text in reference_image_path_and_text_pairs:
                if os.path.exists(image_path):
                    filtered_pairs.append((image_path, text))
                else:
                    logging.warning(
                        "Reference image %s recorded in selector output for shot %s %s frame is missing; skipping it.",
                        image_path,
                        shot_idx,
                        frame_type,
                    )
            if not filtered_pairs:
                logging.warning(
                    "No valid reference images available for shot %s %s frame; proceeding with prompt only.",
                    shot_idx,
                    frame_type,
                )
            prefix_prompt = ""
            for i, (image_path, text) in enumerate(filtered_pairs):
                prefix_prompt += f"Image {i}: {text}\n"
            prompt = selector_output["text_prompt"]
            prompt = f"{prefix_prompt}\n{prompt}" if prefix_prompt else prompt
            reference_image_paths = [item[0] for item in filtered_pairs]

            attempt_limit = (
                self.max_first_frame_attempts if frame_type == "first_frame" else 1
            )
            reference_ff_path, _ = first_shot_ff_path_and_text_pair
            best_record: Optional[Dict[str, Any]] = None

            for attempt in range(1, attempt_limit + 1):
                frame_image: ImageOutput = (
                    await self.image_generator.generate_single_image(
                        prompt=prompt,
                        reference_image_paths=reference_image_paths,
                        size="1600x900",
                    )
                )
                frame_image.save(frame_image_path)
                clip_sim = None
                llm_decision = None
                status = "accepted"
                accepted = True
                if (
                    frame_type == "first_frame"
                    and reference_ff_path
                    and os.path.exists(reference_ff_path)
                ):
                    clip_sim = clip_image_similarity(
                        reference_ff_path, frame_image_path
                    )
                    if (
                        clip_sim is not None
                        and clip_sim < self.clip_similarity_threshold
                    ):
                        if self.llm_review_enabled:
                            llm_decision = self._llm_review_images(
                                reference_ff_path, frame_image_path, clip_sim
                            )
                            accepted = bool(llm_decision.get("accepted"))
                            status = "llm_accepted" if accepted else "llm_rejected"
                        else:
                            accepted = False
                            status = "llm_review_required"

                record = {
                    "attempt": attempt,
                    "clip_similarity": clip_sim,
                    "clip_threshold": self.clip_similarity_threshold
                    if clip_sim is not None
                    else None,
                    "llm_decision": llm_decision,
                    "accepted": accepted,
                    "status": status,
                    "bytes": None,
                }
                if frame_type == "first_frame":
                    with open(frame_image_path, "rb") as f:
                        record["bytes"] = f.read()

                is_better = False
                if best_record is None:
                    is_better = True
                elif (
                    clip_sim is not None
                    and best_record.get("clip_similarity") is not None
                ):
                    is_better = clip_sim > best_record["clip_similarity"]
                elif (
                    best_record.get("clip_similarity") is None and clip_sim is not None
                ):
                    is_better = True

                if is_better:
                    best_record = record

                if accepted:
                    best_record = record
                    break

                if attempt < attempt_limit:
                    await asyncio.sleep(self.first_frame_retry_backoff)

            if best_record is None:
                best_record = {
                    "attempt": attempt_limit,
                    "clip_similarity": None,
                    "accepted": True,
                }
            selected_record = best_record
            if selected_record and selected_record.get("bytes"):
                with open(frame_image_path, "wb") as f:
                    f.write(selected_record["bytes"])

            print(
                f"[Stage] Generated {frame_type} frame for shot {shot_idx}, saved to {frame_image_path}."
            )

            attempts_used = (
                selected_record.get("attempt") if selected_record else attempt_limit
            )
            report = {
                "shot_idx": shot_idx,
                "frame_type": frame_type,
                "accepted_attempt": selected_record.get("attempt")
                if selected_record
                else None,
                "total_attempts": attempts_used,
                "clip_similarity": selected_record.get("clip_similarity")
                if selected_record
                else None,
                "clip_threshold": selected_record.get("clip_threshold")
                if selected_record
                else None,
                "reference_frame_path": reference_ff_path,
                "reference_signature_available": reference_ff_path is not None,
                "status": "accepted"
                if selected_record and selected_record.get("accepted")
                else "best_effort",
                "timestamp": time.time(),
                "image_path": frame_image_path,
                "llm_decision": selected_record.get("llm_decision")
                if selected_record
                else None,
            }
            self._record_first_frame_report(shot_idx, frame_type, report)

        self.frame_events[shot_idx][frame_type].set()
        return frame_image_path

    async def construct_camera_tree(
        self,
        shot_descriptions: List[ShotDescription],
    ):
        camera_tree_path = os.path.join(self.working_dir, "camera_tree.json")

        if os.path.exists(camera_tree_path):
            with open(camera_tree_path, "r", encoding="utf-8") as f:
                camera_tree = json.load(f)
            camera_tree = [Camera.model_validate(camera) for camera in camera_tree]
            print(f"[Cache] Loaded {len(camera_tree)} cameras from existing file.")
            self.model_call_logger.cached(
                "camera_tree.build",
                metadata={"path": camera_tree_path, "cameras": len(camera_tree)},
            )
            return camera_tree

        # Try Camera Tree Orchestrator first (conversational approach)
        if self.use_camera_tree_orchestrator and self.camera_tree_orchestrator:
            print(
                "[Camera Tree] Using conversational orchestrator instead of one-shot LLM..."
            )
            try:
                call_id = self.model_call_logger.start("camera_tree.orchestrator")
                (
                    camera_tree,
                    metrics,
                ) = await self.camera_tree_orchestrator.orchestrate_camera_tree(
                    shot_descriptions=shot_descriptions,
                    working_dir=self.working_dir,
                )
                self.model_call_logger.end(
                    call_id,
                    metadata={
                        "cameras": len(camera_tree),
                        "parallel_groups": len(metrics.get("parallel_groups", [])),
                        "conversation_turns": metrics.get("conversation_turns", 0),
                    },
                )
                print(
                    f"[Camera Tree Orchestrator] Built {len(camera_tree)} cameras via conversational orchestration."
                )
                print(
                    f"[Camera Tree Orchestrator] Execution plan: {metrics.get('parallel_groups', [])} parallel levels"
                )

                # Save camera tree
                with open(camera_tree_path, "w", encoding="utf-8") as f:
                    json.dump(
                        [camera.model_dump() for camera in camera_tree],
                        f,
                        ensure_ascii=False,
                        indent=4,
                    )
                print(
                    f"[Stage] Constructed camera tree and saved to {camera_tree_path}."
                )
                return camera_tree
            except Exception as exc:
                logging.warning(
                    f"[Camera Tree Orchestrator] Failed: {exc}. Falling back to traditional method."
                )
                self.model_call_logger.end(call_id, status="failed")

        # Fallback to traditional method
        cameras = self._camera_tree_from_structured(shot_descriptions)
        if cameras is None:
            cameras = []
            for shot_description in shot_descriptions:
                if shot_description.cam_idx not in [camera.idx for camera in cameras]:
                    cameras.append(
                        Camera(
                            idx=shot_description.cam_idx,
                            active_shot_idxs=[shot_description.idx],
                        )
                    )
                else:
                    cameras[shot_description.cam_idx].active_shot_idxs.append(
                        shot_description.idx
                    )

            call_id = self.model_call_logger.start("camera_tree.build")
            try:
                camera_tree = await self.camera_image_generator.construct_camera_tree(
                    cameras=cameras, shot_descs=shot_descriptions
                )
            except Exception:
                self.model_call_logger.end(call_id, status="failed")
                raise
            else:
                self.model_call_logger.end(
                    call_id, metadata={"cameras": len(camera_tree)}
                )
        else:
            camera_tree = cameras
            print(
                f"[Camel] Constructed camera tree locally from structured scenes (cameras: {len(camera_tree)})."
            )
            self.model_call_logger.camel_bypass(
                "camera_tree.build",
                metadata={"cameras": len(camera_tree)},
            )
        with open(camera_tree_path, "w", encoding="utf-8") as f:
            json.dump(
                [camera.model_dump() for camera in camera_tree],
                f,
                ensure_ascii=False,
                indent=4,
            )
        print(f"[Stage] Constructed camera tree and saved to {camera_tree_path}.")
        return camera_tree

    async def extract_characters(
        self,
        script: str,
    ):
        save_path = os.path.join(self.working_dir, "characters.json")

        if os.path.exists(save_path):
            with open(save_path, "r", encoding="utf-8") as f:
                characters = json.load(f)
            characters = [
                CharacterInScene.model_validate(character) for character in characters
            ]
            print(f"[Cache] Loaded {len(characters)} characters from existing file.")
            self.model_call_logger.cached(
                "character_extractor.script",
                metadata={"path": save_path, "count": len(characters)},
            )
        else:
            call_id = self.model_call_logger.start("character_extractor.script")
            try:
                characters = await self.character_extractor.extract_characters(script)
            except Exception:
                self.model_call_logger.end(call_id, status="failed")
                raise
            else:
                self.model_call_logger.end(call_id, metadata={"count": len(characters)})
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(
                    [character.model_dump() for character in characters],
                    f,
                    ensure_ascii=False,
                    indent=4,
                )
            print(
                f"[Stage] Extracted {len(characters)} characters from script and saved to {save_path}."
            )

        for character in characters:
            self.character_portrait_events[character.idx] = asyncio.Event()

        return characters

    async def generate_character_portraits(
        self,
        characters: List[CharacterInScene],
        character_portraits_registry: Optional[Dict[str, Dict[str, Dict[str, str]]]],
        style: str,
    ):
        character_portraits_registry_path = os.path.join(
            self.working_dir, "character_portraits_registry.json"
        )
        if character_portraits_registry is None:
            if os.path.exists(character_portraits_registry_path):
                with open(
                    character_portraits_registry_path, "r", encoding="utf-8"
                ) as f:
                    character_portraits_registry = json.load(f)
            else:
                character_portraits_registry = {}

        tasks = [
            self.generate_portraits_for_single_character(character, style)
            for character in characters
            if character.identifier_in_scene not in character_portraits_registry
        ]
        if tasks:
            call_id = self.model_call_logger.start(
                "image_generator.character_portraits",
                metadata={"pending": len(tasks)},
            )
            for future in asyncio.as_completed(tasks):
                character_portraits_registry.update(await future)
                with open(
                    character_portraits_registry_path, "w", encoding="utf-8"
                ) as f:
                    json.dump(
                        character_portraits_registry, f, ensure_ascii=False, indent=4
                    )

            print(
                f"[Stage] Completed character portrait generation for {len(characters)} characters."
            )
            self.model_call_logger.end(
                call_id,
                metadata={"generated": len(character_portraits_registry)},
            )
        else:
            print(
                "[Cache] All characters already have portraits, skipping portrait generation."
            )
            self.model_call_logger.cached(
                "image_generator.character_portraits",
                reason="portraits_exist",
                metadata={"count": len(character_portraits_registry)},
            )
        return character_portraits_registry

    async def generate_portraits_for_single_character(
        self,
        character: CharacterInScene,
        style: str,
    ):
        character_dir = os.path.join(
            self.working_dir,
            "character_portraits",
            f"{character.idx}_{character.identifier_in_scene}",
        )
        os.makedirs(character_dir, exist_ok=True)

        front_portrait_path = os.path.join(character_dir, "front.png")
        if os.path.exists(front_portrait_path):
            pass
        else:
            front_portrait_output = (
                await self.character_portraits_generator.generate_front_portrait(
                    character, style
                )
            )
            front_portrait_output.save(front_portrait_path)

        side_portrait_path = os.path.join(character_dir, "side.png")
        if os.path.exists(side_portrait_path):
            pass
        else:
            side_portrait_output = (
                await self.character_portraits_generator.generate_side_portrait(
                    character, front_portrait_path
                )
            )
            side_portrait_output.save(side_portrait_path)

        back_portrait_path = os.path.join(character_dir, "back.png")
        if os.path.exists(back_portrait_path):
            pass
        else:
            back_portrait_output = (
                await self.character_portraits_generator.generate_back_portrait(
                    character, front_portrait_path
                )
            )
            back_portrait_output.save(back_portrait_path)

        self.character_portrait_events[character.idx].set()

        print(
            f"[Stage] Completed character portrait generation for {character.identifier_in_scene}."
        )

        return {
            character.identifier_in_scene: {
                "front": {
                    "path": front_portrait_path,
                    "description": f"A front view portrait of {character.identifier_in_scene}.",
                },
                "side": {
                    "path": side_portrait_path,
                    "description": f"A side view portrait of {character.identifier_in_scene}.",
                },
                "back": {
                    "path": back_portrait_path,
                    "description": f"A back view portrait of {character.identifier_in_scene}.",
                },
            }
        }

    def _load_camel_structured_scenes(self) -> Optional[List[Dict[str, Any]]]:
        if self._camel_structured_scene_cache is not None:
            return self._camel_structured_scene_cache
        struct_path = os.path.join(self.working_dir, "camel_structured_scenes.json")
        if not os.path.exists(struct_path):
            self._camel_structured_scene_cache = None
            return None
        try:
            with open(struct_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                self._camel_structured_scene_cache = data
                return data
        except (OSError, json.JSONDecodeError) as exc:
            logging.warning(
                "Failed to load structured scenes from %s: %s", struct_path, exc
            )
        self._camel_structured_scene_cache = None
        return None

    def _structured_storyboard_from_script(
        self,
        script: str,
    ) -> Optional[List[ShotBriefDescription]]:
        structured_data = self._load_camel_structured_scenes()
        if structured_data:
            scenes = structured_data
        else:
            lines = [ln.strip() for ln in script.splitlines()]
            if not any(line.lower().startswith("scene title:") for line in lines):
                return None
            scenes = []
            current_scene: Dict[str, Any] = {"title": "", "summary": "", "beats": []}
            section = None
            for line in lines:
                lower = line.lower()
                if lower.startswith("scene title:"):
                    if (
                        current_scene["title"]
                        or current_scene["summary"]
                        or current_scene["beats"]
                    ):
                        scenes.append(dict(current_scene))
                    current_scene = {
                        "title": line.split(":", 1)[-1].strip(),
                        "summary": "",
                        "beats": [],
                    }
                    section = None
                elif lower.startswith("summary:"):
                    section = "summary"
                elif lower.startswith("beats:"):
                    section = "beats"
                elif line.startswith("-") or line.startswith("•"):
                    current_scene["beats"].append(line.lstrip("-•").strip())
                else:
                    if section == "summary":
                        if current_scene["summary"]:
                            current_scene["summary"] += " "
                        current_scene["summary"] += line
                    elif section == "beats":
                        current_scene["beats"].append(line.strip())
            if (
                current_scene["title"]
                or current_scene["summary"]
                or current_scene["beats"]
            ):
                scenes.append(current_scene)

        lines = [ln.strip() for ln in script.splitlines()]
        if not any(line.lower().startswith("scene title:") for line in lines):
            return None

        storyboard: List[ShotBriefDescription] = []
        shot_idx = 0
        for scene in scenes:
            title = scene.get("title", "")
            summary_text = scene.get("summary", "")
            beats = scene.get("beats") or [summary_text or script]
            camel_characters = scene.get("characters") or []
            character_line = None
            if camel_characters:
                formatted_names = []
                for name in camel_characters:
                    clean = name.strip()
                    if not clean:
                        continue
                    formatted_names.append(
                        clean
                        if clean.startswith("<") and clean.endswith(">")
                        else f"<{clean}>"
                    )
                if formatted_names:
                    character_line = "Characters: " + ", ".join(formatted_names)
            for beat in beats:
                lines_to_join: List[str] = []
                if title:
                    lines_to_join.append(f"Scene Title: {title}")
                if summary_text:
                    lines_to_join.append(summary_text)
                if character_line:
                    lines_to_join.append(character_line)
                if beat:
                    lines_to_join.append(f"Beat: {beat}")
                visual_desc = "\n".join(lines_to_join).strip()
                if not visual_desc:
                    continue
                audio_desc = ""
                if beat:
                    audio_desc = f"[Narration] {beat}"
                elif summary_text:
                    audio_desc = f"[Ambience] {summary_text}"
                storyboard.append(
                    ShotBriefDescription(
                        idx=shot_idx,
                        is_last=False,
                        cam_idx=shot_idx,
                        visual_desc=visual_desc,
                        audio_desc=audio_desc,
                    )
                )
                shot_idx += 1

        if storyboard:
            storyboard[-1].is_last = True
        return storyboard

    def _structured_scene_and_beat_for_shot(
        self,
        shot_idx: int,
    ) -> Optional[Tuple[Dict[str, Any], str]]:
        structured = self._load_camel_structured_scenes()
        if not structured:
            return None
        counter = 0
        for scene in structured:
            beats = scene.get("beats") or []
            if not beats:
                fallback = scene.get("summary") or scene.get("title") or ""
                beats = [fallback]
            for beat in beats:
                if counter == shot_idx:
                    return scene, beat
                counter += 1
        return None

    @staticmethod
    def _extract_character_indices(
        text: str,
        characters: List[CharacterInScene],
    ) -> List[int]:
        if not text:
            return []
        pattern = re.compile(r"<([^<>]+)>")
        lowercase_map = {
            character.identifier_in_scene.strip().lower(): character.idx
            for character in characters
        }
        idxs: List[int] = []
        for match in pattern.findall(text):
            key = match.strip().lower()
            idx = lowercase_map.get(key)
            if idx is not None and idx not in idxs:
                idxs.append(idx)
        return idxs

    @staticmethod
    def _infer_variation_type(beat_text: str) -> Tuple[str, str]:
        text = (beat_text or "").lower()
        transition_keywords = [
            "transition",
            "cut",
            "flash",
            "jump",
            "montage",
            "shift",
            "leap",
        ]
        motion_keywords = [
            "enter",
            "exit",
            "walk",
            "run",
            "move",
            "turn",
            "approach",
            "pan",
            "tilt",
        ]
        if any(keyword in text for keyword in transition_keywords):
            return "large", "Beat implies a major transition or time jump."
        if any(keyword in text for keyword in motion_keywords):
            return "medium", "Beat focuses on visible character or camera motion."
        return "small", "Beat describes a localized action with minimal frame change."

    def _structured_shot_description(
        self,
        shot_brief_description: ShotBriefDescription,
        characters: List[CharacterInScene],
    ) -> Optional[ShotDescription]:
        lookup = self._structured_scene_and_beat_for_shot(shot_brief_description.idx)
        if not lookup:
            return None
        scene, beat = lookup
        beat_text = (
            beat
            or scene.get("summary")
            or scene.get("title")
            or shot_brief_description.visual_desc
        )
        visual_desc = shot_brief_description.visual_desc
        variation_type, variation_reason = self._infer_variation_type(beat_text)
        ff_char_idxs = self._extract_character_indices(visual_desc, characters)
        motion_desc = beat_text or visual_desc
        audio_desc = shot_brief_description.audio_desc or f"[Narration] {beat_text}"
        if not audio_desc.strip():
            audio_desc = "[Ambience] Quiet background score inspired by CAMEL beat."
        ff_desc = f"{visual_desc}\n[First Frame Focus] {beat_text}".strip()
        lf_desc = f"{visual_desc}\n[Last Frame Focus] {beat_text}".strip()
        return ShotDescription(
            idx=shot_brief_description.idx,
            is_last=shot_brief_description.is_last,
            cam_idx=shot_brief_description.cam_idx,
            visual_desc=visual_desc,
            variation_type=variation_type,
            variation_reason=variation_reason,
            ff_desc=ff_desc,
            ff_vis_char_idxs=ff_char_idxs,
            lf_desc=lf_desc,
            lf_vis_char_idxs=ff_char_idxs,
            motion_desc=motion_desc,
            audio_desc=audio_desc,
        )

    def _camera_tree_from_structured(
        self,
        shot_descriptions: List[ShotDescription],
    ) -> Optional[List[Camera]]:
        structured = self._load_camel_structured_scenes()
        if not structured:
            return None
        cameras: List[Camera] = []
        for shot in shot_descriptions:
            parent_idx = shot.idx - 1 if shot.idx > 0 else None
            cameras.append(
                Camera(
                    idx=shot.cam_idx,
                    active_shot_idxs=[shot.idx],
                    parent_cam_idx=parent_idx,
                    parent_shot_idx=parent_idx,
                    reason="Derived from CAMEL structured scenes ordering.",
                    is_parent_fully_covers_child=True
                    if parent_idx is not None
                    else None,
                    missing_info=None,
                )
            )
        return cameras

    def _load_camel_society_storyboard(self) -> Optional[List[ShotBriefDescription]]:
        path = os.path.join(self.working_dir, "camel_society_storyboard.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logging.warning(
                "Failed to read CAMEL society storyboard at %s: %s", path, exc
            )
            return None
        shots = payload.get("shots")
        if not isinstance(shots, list):
            logging.warning(
                "CAMEL society storyboard at %s missing 'shots' list.", path
            )
            return None

        briefs: List[ShotBriefDescription] = []
        self.camel_society_shot_descriptions.clear()
        for entry in shots:
            try:
                idx = int(entry.get("idx", len(briefs)))
                cam_idx = int(entry.get("cam_idx", idx))
                visual_desc = entry.get("visual_desc", "")
                audio_desc = entry.get("audio_desc", "")
                variation_type = entry.get("variation_type", "medium")
                variation_reason = entry.get("variation_reason", "")
                ff_desc = entry.get("ff_desc", visual_desc)
                lf_desc = entry.get("lf_desc", visual_desc)
                motion_desc = entry.get("motion_desc", "")
                _ff_vis_chars = entry.get("ff_vis_chars", [])
                _lf_vis_chars = entry.get("lf_vis_chars", [])
            except Exception as exc:
                logging.warning("Skipping invalid CAMEL society shot entry: %s", exc)
                continue

            briefs.append(
                ShotBriefDescription(
                    idx=idx,
                    is_last=False,
                    cam_idx=cam_idx,
                    visual_desc=visual_desc,
                    audio_desc=audio_desc,
                )
            )
            self.camel_society_shot_descriptions[idx] = ShotDescription(
                idx=idx,
                is_last=False,
                cam_idx=cam_idx,
                visual_desc=visual_desc,
                variation_type=variation_type,
                variation_reason=variation_reason,
                ff_desc=ff_desc,
                ff_vis_char_idxs=[],
                lf_desc=lf_desc,
                lf_vis_char_idxs=[],
                motion_desc=motion_desc,
                audio_desc=audio_desc,
            )

        if not briefs:
            self.camel_society_shot_descriptions.clear()
            return None

        briefs[-1].is_last = True
        self.camel_society_shot_descriptions[briefs[-1].idx].is_last = True
        print(f"[Camel] Loaded {len(briefs)} shots from CAMEL society storyboard.")
        return briefs

    def _structured_reference_selection(
        self,
        shot_idx: int,
        frame_type: str,
        frame_description: str,
        available_image_path_and_text_pairs: List[Tuple[str, str]],
    ) -> Optional[Dict[str, Any]]:
        lookup = self._structured_scene_and_beat_for_shot(shot_idx)
        if not lookup:
            return None
        scene, beat = lookup
        trimmed_pairs = available_image_path_and_text_pairs[
            : min(4, len(available_image_path_and_text_pairs))
        ]
        prompt_lines = [
            f"Create the {frame_type.replace('_', ' ')} for shot {shot_idx} derived from CAMEL storyboard.",
        ]
        if scene.get("title"):
            prompt_lines.append(f"Scene Title: {scene['title']}")
        if scene.get("summary"):
            prompt_lines.append(f"Summary: {scene['summary']}")
        if beat:
            prompt_lines.append(f"Beat Focus: {beat}")
        if frame_description:
            prompt_lines.append(f"Frame Description: {frame_description}")
        prompt_lines.append(
            "Maintain character and environment consistency with the provided reference images."
        )
        return {
            "reference_image_path_and_text_pairs": trimmed_pairs,
            "text_prompt": "\n".join(prompt_lines).strip(),
        }

    @staticmethod
    def _normalize_storyboard_override(raw: List[Any]) -> List[ShotBriefDescription]:
        """
        Convert a list of dicts (from orchestrator) into ShotBriefDescription.
        Expect keys like description/prompt/text and optional audio.
        """
        result: List[ShotBriefDescription] = []
        if not isinstance(raw, list):
            return result
        for idx, entry in enumerate(raw):
            if isinstance(entry, dict):
                visual = (
                    entry.get("visual_desc")
                    or entry.get("description")
                    or entry.get("prompt")
                    or ""
                )
                audio = (
                    entry.get("audio_desc")
                    or entry.get("audio")
                    or entry.get("dialogue")
                    or ""
                )
            else:
                visual = str(entry)
                audio = ""
            if not visual:
                visual = f"Shot {idx}: (from orchestrator storyboard)"
            try:
                brief = ShotBriefDescription(
                    idx=entry.get("idx", idx) if isinstance(entry, dict) else idx,
                    is_last=False,
                    cam_idx=entry.get("cam_idx", idx)
                    if isinstance(entry, dict)
                    else idx,
                    visual_desc=visual,
                    audio_desc=audio,
                )
            except Exception:
                continue
            result.append(brief)
        if result:
            result[-1].is_last = True
        return result

    async def design_storyboard(
        self,
        script: str,
        characters: List[CharacterInScene],
        user_requirement: str,
    ):
        storyboard_path = os.path.join(self.working_dir, "storyboard.json")
        society_storyboard = self._load_camel_society_storyboard()
        if society_storyboard:
            storyboard = society_storyboard
            with open(storyboard_path, "w", encoding="utf-8") as f:
                json.dump(
                    [shot.model_dump() for shot in storyboard],
                    f,
                    ensure_ascii=False,
                    indent=4,
                )
            print(
                f"[Camel] Loaded storyboard from CAMEL society file ({len(storyboard)} shots)."
            )
        elif os.path.exists(storyboard_path):
            with open(storyboard_path, "r", encoding="utf-8") as f:
                storyboard = json.load(f)
            storyboard = [
                ShotBriefDescription.model_validate(shot) for shot in storyboard
            ]
            print(
                f"[Cache] Loaded {len(storyboard)} shot brief descriptions from existing file."
            )
            self.model_call_logger.cached(
                "storyboard.design",
                metadata={"path": storyboard_path, "shots": len(storyboard)},
            )
        else:
            structured = self._structured_storyboard_from_script(script)
            if structured:
                storyboard = structured
                with open(storyboard_path, "w", encoding="utf-8") as f:
                    json.dump(
                        [shot.model_dump() for shot in storyboard],
                        f,
                        ensure_ascii=False,
                        indent=4,
                    )
                print(
                    f"[Camel] Built storyboard locally using structured script (shots: {len(storyboard)})."
                )
                self.model_call_logger.camel_bypass(
                    "storyboard.design",
                    metadata={"shots": len(storyboard)},
                )
            else:
                print("[Stage] Designing storyboard...")
                call_id = self.model_call_logger.start("storyboard.design")
                try:
                    storyboard = await self.storyboard_artist.design_storyboard(
                        script=script,
                        characters=characters,
                        user_requirement=user_requirement,
                        retry_timeout=150,
                    )
                except Exception:
                    self.model_call_logger.end(call_id, status="failed")
                    raise
                else:
                    self.model_call_logger.end(
                        call_id, metadata={"shots": len(storyboard)}
                    )
                with open(storyboard_path, "w", encoding="utf-8") as f:
                    json.dump(
                        [shot.model_dump() for shot in storyboard],
                        f,
                        ensure_ascii=False,
                        indent=4,
                    )
                print(f"[Stage] Designed storyboard and saved to {storyboard_path}.")

        for shot_brief_description in storyboard:
            self.shot_desc_events[shot_brief_description.idx] = asyncio.Event()

        return storyboard

    async def decompose_visual_descriptions(
        self,
        shot_brief_descriptions: List[ShotBriefDescription],
        characters: List[CharacterInScene],
    ):
        tasks = [
            self.decompose_visual_description_for_single_shot_brief_description(
                shot_brief_description, characters
            )
            for shot_brief_description in shot_brief_descriptions
        ]

        shot_descriptions = await asyncio.gather(*tasks)
        return shot_descriptions

    async def decompose_visual_description_for_single_shot_brief_description(
        self,
        shot_brief_description: ShotBriefDescription,
        characters: List[CharacterInScene],
    ):
        shot_description_path = os.path.join(
            self.working_dir,
            "shots",
            f"{shot_brief_description.idx}",
            "shot_description.json",
        )
        os.makedirs(os.path.dirname(shot_description_path), exist_ok=True)

        if os.path.exists(shot_description_path):
            with open(shot_description_path, "r", encoding="utf-8") as f:
                shot_description = ShotDescription.model_validate(json.load(f))
            print(
                f"[Cache] Loaded shot {shot_brief_description.idx} description from existing file."
            )
            self.model_call_logger.cached(
                "storyboard.decompose",
                metadata={
                    "shot_idx": shot_brief_description.idx,
                    "path": shot_description_path,
                },
            )
        else:
            if self.camel_society_shot_descriptions:
                camel_desc = self.camel_society_shot_descriptions.pop(
                    shot_brief_description.idx, None
                )
            else:
                camel_desc = None
            if camel_desc:
                shot_description = camel_desc
                with open(shot_description_path, "w", encoding="utf-8") as f:
                    json.dump(
                        shot_description.model_dump(), f, ensure_ascii=False, indent=4
                    )
                print(
                    f"[Camel] Used society storyboard description for shot {shot_brief_description.idx}."
                )
                self.model_call_logger.camel_bypass(
                    "storyboard.decompose",
                    metadata={"shot_idx": shot_brief_description.idx},
                )
            else:
                structured_shot = self._structured_shot_description(
                    shot_brief_description, characters
                )
                if structured_shot:
                    shot_description = structured_shot
                    with open(shot_description_path, "w", encoding="utf-8") as f:
                        json.dump(
                            shot_description.model_dump(),
                            f,
                            ensure_ascii=False,
                            indent=4,
                        )
                    print(
                        f"[Camel] Auto-generated shot {shot_brief_description.idx} description from structured scene."
                    )
                    self.model_call_logger.camel_bypass(
                        "storyboard.decompose",
                        metadata={"shot_idx": shot_brief_description.idx},
                    )
                else:
                    call_id = self.model_call_logger.start(
                        "storyboard.decompose",
                        metadata={"shot_idx": shot_brief_description.idx},
                    )
                    try:
                        shot_description = (
                            await self.storyboard_artist.decompose_visual_description(
                                shot_brief_desc=shot_brief_description,
                                characters=characters,
                                retry_timeout=120,
                            )
                        )
                    except Exception:
                        self.model_call_logger.end(call_id, status="failed")
                        raise
                    else:
                        self.model_call_logger.end(
                            call_id, metadata={"shot_idx": shot_brief_description.idx}
                        )
                    with open(shot_description_path, "w", encoding="utf-8") as f:
                        json.dump(
                            shot_description.model_dump(),
                            f,
                            ensure_ascii=False,
                            indent=4,
                        )
                    print(
                        f"[Stage] Decomposed visual description for shot {shot_brief_description.idx} and saved to {shot_description_path}."
                    )

        # Ensure the event dictionary has an entry for this shot index.
        if shot_brief_description.idx not in self.shot_desc_events:
            self.shot_desc_events[shot_brief_description.idx] = asyncio.Event()
        self.shot_desc_events[shot_brief_description.idx].set()

        if shot_description.variation_type in ["medium", "large"]:
            self.frame_events[shot_brief_description.idx] = {
                "first_frame": asyncio.Event(),
                "last_frame": asyncio.Event(),
            }
        else:
            self.frame_events[shot_brief_description.idx] = {
                "first_frame": asyncio.Event(),
            }

        return shot_description
