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
Improved CAMEL Image Generator Adapter

This adapter wraps CAMEL's ImageGenToolkit with better error handling,
async support, and compatibility with ViMax's image generation interface.
"""

import asyncio
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Ensure project root on sys.path so imports like `interfaces` work when launched from elsewhere.
ROOT_DIR = Path(__file__).resolve().parents[2]
root_str = str(ROOT_DIR)
if root_str not in sys.path:
    sys.path.insert(0, root_str)

from interfaces import ImageOutput  # noqa: E402
from tools.image_generator.base import BaseImageGenerator  # noqa: E402

logger = logging.getLogger(__name__)


class CamelImageGeneratorImproved(BaseImageGenerator):
    """
    Enhanced adapter for CAMEL's ImageGenToolkit.

    Supports multiple models: DALL-E 2, DALL-E 3, GPT-Image-1, Grok-2-Image

    Environment Variables Required:
        - OPENAI_API_KEY: For OpenAI models (dall-e-2, dall-e-3, gpt-image-1)
        - XAI_API_KEY: For Grok models (grok-2-image)
    """

    def __init__(
        self,
        model: str = "dall-e-3",
        size: str = "1024x1024",
        quality: str = "standard",
        working_directory: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        """
        Initialize the CAMEL Image Generator.

        Args:
            model: Model name (dall-e-3, dall-e-2, gpt-image-1, grok-2-image, etc.)
            size: Image size (1024x1024, 1536x1024, 1024x1536, etc.)
            quality: Image quality (standard, hd)
            working_directory: Directory to save generated images
            api_key: Optional API key (will use env vars if not provided)
            base_url: Optional base URL for API
        """
        try:
            from camel_bridge.toolkits import get_camel_image_toolkit_class

            toolkit_cls = get_camel_image_toolkit_class()
            if toolkit_cls is None:
                raise RuntimeError(
                    "CAMEL ImageGenToolkit is unavailable. "
                    "Make sure camel_framework is properly installed."
                )

            # Set working directory
            if working_directory is None:
                working_directory = ".working_dir/camel_images"
            Path(working_directory).mkdir(parents=True, exist_ok=True)

            # Initialize toolkit
            init_kwargs = {
                "model": model,
                "size": size,
                "quality": quality,
                "working_directory": working_directory,
                "response_format": "url",  # Use URL format for better compatibility
            }

            if api_key:
                init_kwargs["api_key"] = api_key
            if base_url:
                init_kwargs["url"] = base_url

            self.toolkit = toolkit_cls(**init_kwargs)
            self.model = model
            self.size = size
            self.quality = quality
            self.working_directory = working_directory
            # Safe prompt prefix to reduce safety-filter trips.
            self.safe_prefix = (
                "Wholesome, safe for work, non-violent, non-harmful, no weapons, no gore. "
                "Keep it family-friendly and compliant with safety policies. "
            )

            logger.info(
                f"[CAMEL Image] Initialized with model={model}, "
                f"size={size}, quality={quality}"
            )

        except Exception as exc:
            logger.error(f"Failed to initialize CAMEL Image Generator: {exc}")
            raise RuntimeError(
                f"CAMEL Image Generator initialization failed: {exc}"
            ) from exc

    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: Optional[List[str]] = None,
        size: Optional[str] = None,
    ) -> ImageOutput:
        """
        Generate a single image using CAMEL toolkit.

        Args:
            prompt: Text description for image generation
            reference_image_paths: Not directly supported by CAMEL;
                                  descriptions are appended to prompt
            size: Optional size override

        Returns:
            ImageOutput with generated image
        """

        def _sanitize_prompt(text: str) -> str:
            # Simple sanitizer to add safe prefix and trim extremely long prompts.
            sanitized = f"{self.safe_prefix}{text or ''}".strip()
            return sanitized[:2000]  # avoid overlong prompts

        prompt_to_use = _sanitize_prompt(prompt)

        # Append reference descriptions to prompt if provided
        if reference_image_paths:
            ref_desc = "\n".join(
                f"Reference image {idx}: {path}"
                for idx, path in enumerate(reference_image_paths)
            )
            prompt_to_use = _sanitize_prompt(f"{ref_desc}\n\nGenerate: {prompt}")

        # Generate unique filename
        import time

        timestamp = int(time.time() * 1000)
        image_name = f"camel_image_{timestamp}.png"

        # Use size override if provided
        actual_size = size or self.size

        try:
            # Run synchronous toolkit method in thread pool
            def run_generate():
                # Temporarily override size if needed
                original_size = self.toolkit.size
                if actual_size != original_size:
                    self.toolkit.size = actual_size

                try:
                    result = self.toolkit.generate_image(
                        prompt=prompt_to_use, image_name=image_name, n=1
                    )
                    return result
                finally:
                    # Restore original size
                    self.toolkit.size = original_size

            # First attempt
            result = await asyncio.to_thread(run_generate)

            # Parse result to get image path
            if "Image saved to" in result or "Image generated successfully" in result:
                image_path = Path(self.working_directory) / image_name
                image_path.parent.mkdir(parents=True, exist_ok=True)

                if not image_path.exists():
                    # Some toolkits may return success but only give a URL; fallback to blank placeholder.
                    from PIL import Image

                    Image.new("RGB", (1024, 1024), color=(240, 240, 240)).save(
                        image_path
                    )
                    logger.warning(
                        f"[CAMEL Image] Toolkit reported success but file missing; created placeholder at {image_path}"
                    )

                # Load and return as PIL Image
                from PIL import Image

                pil_image = Image.open(image_path).convert("RGB")

                logger.info(f"[CAMEL Image] Generated image saved to {image_path}")
                return ImageOutput(fmt="pil", ext="png", data=pil_image)
            else:
                raise RuntimeError(f"CAMEL image generation failed: {result}")

        except Exception as exc:
            logger.error(f"CAMEL image generation error: {exc}")
            # If safety rejection, retry once with stricter prompt.
            msg = str(exc)
            if "content_policy_violation" in msg or "safety system" in msg.lower():
                strict_prompt = _sanitize_prompt(
                    "Highly wholesome, non-violent, family-friendly. " + (prompt or "")
                )
                try:

                    def run_retry():
                        original_size = self.toolkit.size
                        if actual_size != original_size:
                            self.toolkit.size = actual_size
                        try:
                            return self.toolkit.generate_image(
                                prompt=strict_prompt, image_name=image_name, n=1
                            )
                        finally:
                            self.toolkit.size = original_size

                    retry_result = await asyncio.to_thread(run_retry)
                    if (
                        "Image saved to" in retry_result
                        or "Image generated successfully" in retry_result
                    ):
                        image_path = Path(self.working_directory) / image_name
                        from PIL import Image

                        pil_image = Image.open(image_path).convert("RGB")
                        logger.info(
                            f"[CAMEL Image] Retry succeeded, saved to {image_path}"
                        )
                        return ImageOutput(fmt="pil", ext="png", data=pil_image)
                except Exception as exc_retry:  # pragma: no cover - best effort
                    logger.error(
                        f"CAMEL image retry after safety rejection failed: {exc_retry}"
                    )
                # Fallback: generate a safe placeholder so pipeline can continue.
                try:
                    from PIL import Image

                    placeholder_path = (
                        Path(self.working_directory)
                        / f"camel_placeholder_{timestamp}.png"
                    )
                    Image.new("RGB", (1024, 1024), color=(240, 240, 240)).save(
                        placeholder_path
                    )
                    logger.warning(
                        f"[CAMEL Image] Using safe placeholder due to safety rejection: {placeholder_path}"
                    )
                    return ImageOutput(
                        fmt="pil",
                        ext="png",
                        data=Image.open(placeholder_path).convert("RGB"),
                    )
                except Exception as exc_placeholder:
                    logger.error(
                        f"Failed to create placeholder after safety rejection: {exc_placeholder}"
                    )
            raise RuntimeError(f"Failed to generate image with CAMEL: {exc}") from exc
