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
"""
CAMEL Sora Video Generator Adapter

This adapter wraps CAMEL's SoraVideoToolkit to integrate Sora-2 video
generation with ViMax's video generation interface.
"""

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

from tools.video_generator.base import BaseVideoGenerator, VideoGeneratorOutput

logger = logging.getLogger(__name__)

# Ensure camel_framework is on path
ROOT_DIR = Path(__file__).resolve().parents[2]
camel_path = str(ROOT_DIR / "camel_framework")
if camel_path not in sys.path:
    sys.path.insert(0, camel_path)


class CamelSoraVideoGenerator(BaseVideoGenerator):
    """
    Adapter for CAMEL's SoraVideoToolkit (Sora-2 video generation).

    This adapter integrates Sora-2 API with ViMax's video generation pipeline,
    supporting both text-to-video and image-to-video generation.

    Environment Variables Required:
        - SORA_API_KEY: API key for Sora service

    Supported Providers:
        - OpenAI-HK (api.openai-hk.com)
        - Other Sora-2 compatible endpoints
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai-hk.com",
        model: str = "sora-2",
        fallback_models: Optional[List[str]] = None,
        orientation: str = "landscape",
        size: str = "1280x720",
        duration: int = 10,
        poll_interval: float = 2.0,
        max_retries_per_model: int = 3,
    ):
        """
        Initialize the CAMEL Sora Video Generator.

        Args:
            api_key: Sora API key (will use SORA_API_KEY env var if not provided)
            base_url: Base URL for Sora API endpoint
            model: Sora model to use (e.g., "sora-2")
            fallback_models: List of fallback models to try
            orientation: Video orientation ("landscape" or "portrait")
            size: Video resolution (e.g., "1280x720")
            duration: Video duration in seconds
            poll_interval: Polling interval for task status check
            max_retries_per_model: Maximum retries per model
        """
        try:
            from camel.toolkits.sora_video_toolkit import SoraVideoToolkit

            # Validate or set API key
            final_api_key = api_key or os.getenv("SORA_API_KEY")
            if not final_api_key:
                raise ValueError(
                    "SORA_API_KEY environment variable must be set or "
                    "api_key must be provided as parameter."
                )

            # Initialize the toolkit
            self.toolkit = SoraVideoToolkit(
                api_key=final_api_key,
                base_url=base_url,
                model=model,
                fallback_models=fallback_models or [],
                orientation=orientation,
                size=size,
                duration=duration,
                poll_interval=poll_interval,
                max_retries_per_model=max_retries_per_model,
            )

            # Store parameters
            self.api_key = final_api_key
            self.base_url = base_url
            self.model = model
            self.fallback_models = fallback_models or []
            self.orientation = orientation
            self.size = size
            self.duration = duration
            self.poll_interval = poll_interval
            self.max_retries_per_model = max_retries_per_model

            logger.info(
                f"[CAMEL Sora] Initialized with model={model}, "
                f"size={size}, duration={duration}s, "
                f"base_url={base_url}"
            )

        except Exception as exc:
            logger.error(f"Failed to initialize CAMEL Sora Video Generator: {exc}")
            raise RuntimeError(
                f"CAMEL Sora Video Generator initialization failed: {exc}"
            ) from exc

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str],
    ) -> VideoGeneratorOutput:
        """
        Generate a video using CAMEL Sora toolkit.

        Args:
            prompt: Text description for video generation
            reference_image_paths: List of image paths (only first one is used)

        Returns:
            VideoGeneratorOutput with video URL and metadata
        """
        try:
            # Decide whether to use image-to-video or text-to-video
            if reference_image_paths and reference_image_paths[0]:
                # Validate image path
                image_path = reference_image_paths[0]
                if not os.path.exists(image_path):
                    logger.warning(
                        f"[CAMEL Sora] Reference image not found: {image_path}, "
                        "falling back to text-only generation"
                    )
                    response = await self.toolkit.generate_video_from_text(
                        text_prompt=prompt,
                        model=self.model,
                        duration=self.duration,
                        size=self.size,
                    )
                else:
                    logger.info(
                        f"[CAMEL Sora] Generating video from image: {image_path}"
                    )
                    response = await self.toolkit.generate_video_from_image(
                        image_path=image_path,
                        text_prompt=prompt,
                        model=self.model,
                        duration=self.duration,
                        size=self.size,
                    )
            else:
                logger.info("[CAMEL Sora] Generating video from text only")
                response = await self.toolkit.generate_video_from_text(
                    text_prompt=prompt,
                    model=self.model,
                    duration=self.duration,
                    size=self.size,
                )

            # Check for errors
            if not response.get("success"):
                error_msg = response.get("error", "Unknown error")
                raise RuntimeError(f"Sora video generation failed: {error_msg}")

            # Extract video URL
            video_url = response.get("video_url")
            if not video_url:
                raise RuntimeError(f"No video URL found in Sora response: {response}")

            logger.info(f"[CAMEL Sora] Video generated successfully: {video_url}")

            # Build metadata
            metadata = {
                "provider": "camel_sora",
                "model": self.model,
                "base_url": self.base_url,
                "duration": self.duration,
                "size": self.size,
                "orientation": self.orientation,
                "task_id": response.get("task_id"),
            }
            metadata.update(response.get("metadata", {}))

            return VideoGeneratorOutput(
                fmt="url",
                ext="mp4",
                data=video_url,
                metadata=metadata,
            )

        except Exception as exc:
            logger.error(f"CAMEL Sora video generation error: {exc}")
            raise RuntimeError(
                f"Failed to generate video with CAMEL Sora: {exc}"
            ) from exc
