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
CAMEL Nano-Banana (Gemini 2.5 Flash Image) Adapter

This adapter provides a CAMEL-compatible interface for Google's Gemini 2.5 Flash Image
(also known as Nano-Banana), allowing seamless integration with ViMax pipelines.
"""

import asyncio
import base64
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional
import requests

# Ensure project root on sys.path
ROOT_DIR = Path(__file__).resolve().parents[2]
root_str = str(ROOT_DIR)
if root_str not in sys.path:
    sys.path.insert(0, root_str)

from interfaces import ImageOutput  # noqa: E402
from tools.image_generator.base import BaseImageGenerator  # noqa: E402

logger = logging.getLogger(__name__)


class CamelNanoBananaImageGenerator(BaseImageGenerator):
    """
    CAMEL-compatible adapter for Nano-Banana (Gemini 2.5 Flash Image).

    This adapter wraps Google's Gemini image generation API with a CAMEL-compatible
    interface, allowing it to be used in ViMax pipelines.

    Environment Variables:
        - Official mode (default): GOOGLE_API_KEY
        - Gateway mode (OpenAI-compatible): NANOBANANA_BASE_URL, NANOBANANA_API_KEY, NANOBANANA_MODEL
    """

    def __init__(
        self,
        model: str = "gemini-2.5-flash-image",
        size: str = "1024x1024",
        quality: str = "standard",
        working_directory: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        gateway_base_url: Optional[str] = None,
        gateway_api_key: Optional[str] = None,
        gateway_model: Optional[str] = None,
    ):
        """
        Initialize Nano-Banana Image Generator.

        Args:
            model: Model name (gemini-2.5-flash-image, gemini-3-pro-image)
            size: Image size (ignored for Gemini, uses aspect_ratio instead)
            quality: Image quality (standard, hd)
            working_directory: Directory to save generated images
            api_key: Google API key (will use GOOGLE_API_KEY env var if not provided)
            base_url: Optional base URL (kept for compatibility; use gateway_base_url for OpenAI-compatible mode)
            gateway_base_url: OpenAI-compatible base URL for third-party nano-banana gateway (enables gateway mode)
            gateway_api_key: API key for the gateway
            gateway_model: Model name for gateway (default: nano-banana)
        """
        try:
            # Determine mode
            self.gateway_base_url = gateway_base_url or os.getenv("NANOBANANA_BASE_URL")
            self.gateway_api_key = gateway_api_key or os.getenv("NANOBANANA_API_KEY")
            self.gateway_model = gateway_model or os.getenv(
                "NANOBANANA_MODEL", "nano-banana"
            )

            self.mode = (
                "gateway"
                if (self.gateway_base_url and self.gateway_api_key)
                else "google"
            )

            # Set working directory
            if working_directory is None:
                working_directory = ".working_dir/nanobanana_images"
            Path(working_directory).mkdir(parents=True, exist_ok=True)
            self.working_directory = working_directory

            # Safe prompt prefix
            self.safe_prefix = (
                "Create a wholesome, family-friendly, safe-for-work image. "
                "No violence, weapons, or harmful content. "
            )

            if self.mode == "gateway":
                self.gateway_base_url = self.gateway_base_url.rstrip("/")
                self.size = size
                self.quality = quality
                self.model_name = self.gateway_model
                logger.info(
                    f"[Nano-Banana] Gateway mode enabled base_url={self.gateway_base_url}, model={self.gateway_model}"
                )
            else:
                # Import Google Generative AI library
                import google.generativeai as genai  # type: ignore

                # Get API key
                self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
                if not self.api_key:
                    raise ValueError(
                        "Google API key not provided. Set GOOGLE_API_KEY or pass api_key parameter."
                    )

                # Configure Gemini
                genai.configure(api_key=self.api_key)

                # Set model
                self.model_name = model
                self.model = genai.GenerativeModel(model)

                # Set parameters
                self.size = size
                self.quality = quality
                self.base_url = base_url

                logger.info(
                    f"[Nano-Banana] Google mode initialized model={model}, size={size}, quality={quality}"
                )

        except ImportError as exc:
            logger.error(
                "google-generativeai library not installed. Install with: pip install google-generativeai"
            )
            raise RuntimeError(
                "google-generativeai library required for Nano-Banana in Google mode. "
                "Install with: pip install google-generativeai"
            ) from exc
        except Exception as exc:
            logger.error(f"Failed to initialize Nano-Banana: {exc}")
            raise RuntimeError(f"Nano-Banana initialization failed: {exc}") from exc

    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: Optional[List[str]] = None,
        size: Optional[str] = None,
    ) -> ImageOutput:
        """
        Generate a single image using Nano-Banana (Gemini).

        Args:
            prompt: Text description for image generation
            reference_image_paths: Optional reference images (appended to prompt)
            size: Optional size override (converted to aspect_ratio)

        Returns:
            ImageOutput with generated image
        """

        def _sanitize_prompt(text: str) -> str:
            sanitized = f"{self.safe_prefix}{text or ''}".strip()
            return sanitized[:2000]

        prompt_to_use = _sanitize_prompt(prompt)

        # Append reference descriptions if provided
        if reference_image_paths:
            ref_desc = "\n".join(
                f"Reference style {idx}: {Path(path).stem}"
                for idx, path in enumerate(reference_image_paths)
            )
            prompt_to_use = _sanitize_prompt(f"{ref_desc}\n\n{prompt}")

        # Generate unique filename
        import time

        timestamp = int(time.time() * 1000)
        image_name = f"nanobanana_{timestamp}.png"
        image_path = Path(self.working_directory) / image_name

        try:
            if self.mode == "gateway":
                return await self._generate_via_gateway(
                    prompt_to_use, image_path, size or self.size
                )

            # Generate image using Gemini (official)
            def run_generate():
                generation_config = {
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 40,
                    "max_output_tokens": 8192,
                }
                return self.model.generate_content(
                    prompt_to_use,
                    generation_config=generation_config,
                )

            # Run in thread pool
            response = await asyncio.to_thread(run_generate)

            # Extract image from response
            if hasattr(response, "parts") and response.parts:
                for part in response.parts:
                    if hasattr(part, "inline_data"):
                        # Save image data
                        image_data = part.inline_data.data
                        image_path.parent.mkdir(parents=True, exist_ok=True)

                        with open(image_path, "wb") as f:
                            f.write(image_data)

                        # Load and return as PIL Image
                        from PIL import Image

                        pil_image = Image.open(image_path).convert("RGB")

                        logger.info(
                            f"[Nano-Banana] Generated image saved to {image_path}"
                        )
                        return ImageOutput(fmt="pil", ext="png", data=pil_image)

            # If no image data found, check for text response
            if hasattr(response, "text"):
                logger.warning(
                    f"[Nano-Banana] Got text response instead of image: {response.text}"
                )

            raise RuntimeError("No image data in Gemini response")

        except Exception as exc:
            logger.error(f"Nano-Banana generation error: {exc}")

            # Check if safety rejection
            msg = str(exc)
            if "SAFETY" in msg.upper() or "blocked" in msg.lower():
                logger.warning(
                    "[Nano-Banana] Safety rejection, trying with safer prompt"
                )

                # Retry with safer prompt
                try:
                    safer_prompt = _sanitize_prompt(
                        "Create a very wholesome, innocent, child-friendly image. "
                        + (prompt or "")
                    )

                    if self.mode == "gateway":
                        return await self._generate_via_gateway(
                            safer_prompt, image_path, size or self.size
                        )

                    def run_retry():
                        generation_config = {
                            "temperature": 0.7,
                            "top_p": 0.9,
                            "top_k": 20,
                            "max_output_tokens": 8192,
                        }
                        return self.model.generate_content(
                            safer_prompt,
                            generation_config=generation_config,
                        )

                    retry_response = await asyncio.to_thread(run_retry)

                    if hasattr(retry_response, "parts") and retry_response.parts:
                        for part in retry_response.parts:
                            if hasattr(part, "inline_data"):
                                image_data = part.inline_data.data
                                with open(image_path, "wb") as f:
                                    f.write(image_data)

                                from PIL import Image

                                pil_image = Image.open(image_path).convert("RGB")
                                logger.info(
                                    f"[Nano-Banana] Retry succeeded: {image_path}"
                                )
                                return ImageOutput(fmt="pil", ext="png", data=pil_image)

                except Exception as retry_exc:
                    logger.error(f"[Nano-Banana] Retry failed: {retry_exc}")

            # Create placeholder
            try:
                from PIL import Image

                placeholder = Image.new("RGB", (1024, 1024), color=(240, 240, 240))
                placeholder_path = (
                    Path(self.working_directory) / f"placeholder_{timestamp}.png"
                )
                placeholder.save(placeholder_path)

                logger.warning(
                    f"[Nano-Banana] Using placeholder due to error: {placeholder_path}"
                )
                return ImageOutput(fmt="pil", ext="png", data=placeholder)

            except Exception as placeholder_exc:
                logger.error(f"Failed to create placeholder: {placeholder_exc}")

            raise RuntimeError(
                f"Failed to generate image with Nano-Banana: {exc}"
            ) from exc

    async def _generate_via_gateway(
        self, prompt: str, image_path: Path, size: str
    ) -> ImageOutput:
        """
        Generate image via OpenAI-compatible gateway (e.g., nano-banana proxy).
        """
        url = self.gateway_base_url
        if not url.endswith("/v1"):
            url = url.rstrip("/") + "/v1"
        gen_url = url + "/images/generations"

        headers = {
            "Authorization": f"Bearer {self.gateway_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.gateway_model,
            "prompt": prompt,
            "n": 1,
            "size": size,
            "response_format": "b64_json",
        }
        resp = await asyncio.to_thread(
            lambda: requests.post(gen_url, headers=headers, json=payload, timeout=60)
        )
        resp.raise_for_status()
        data = resp.json()
        items = data.get("data") or data.get("images") or []
        if not items:
            raise RuntimeError(f"No image data returned from gateway: {data}")
        first = items[0]
        image_bytes: Optional[bytes] = None

        # Helper to try downloading from URL
        def _fetch_url(url: str) -> bytes:
            img_resp = requests.get(url, timeout=60)
            img_resp.raise_for_status()
            return img_resp.content

        # Prefer b64_json
        b64 = first.get("b64_json")
        if b64:
            try:
                # Strip data URL prefix, whitespace, and pad
                b64_clean = b64
                if b64_clean.startswith("data:"):
                    try:
                        b64_clean = b64_clean.split(",", 1)[1]
                    except Exception:
                        pass
                b64_clean = "".join(b64_clean.split())
                b64_clean = b64_clean + "=" * (-len(b64_clean) % 4)
                image_bytes = base64.b64decode(b64_clean)
            except Exception:
                # Some gateways return URL in b64_json field; try treat as URL
                if isinstance(b64, str) and b64.startswith("http"):
                    image_bytes = _fetch_url(b64)
                else:
                    # Try raw decode once more; if fails, fall back to URL fields
                    try:
                        image_bytes = base64.b64decode(b64 + "=" * (-len(b64) % 4))
                    except Exception as exc:
                        image_bytes = None
                        logger.warning(
                            f"[Nano-Banana] Failed to decode b64_json, will try URL fields: {exc}"
                        )

        if image_bytes is None:
            # Fallback to URL fields
            url = (
                first.get("url")
                or first.get("image_url")
                or first.get("image")
                or first.get("data", {}).get("url")
            )
            if not url:
                raise RuntimeError(
                    f"No usable b64_json or url in gateway response: {first}"
                )
            try:
                image_bytes = _fetch_url(url)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to fetch image from gateway url {url}: {exc}"
                ) from exc

        image_path.parent.mkdir(parents=True, exist_ok=True)
        with open(image_path, "wb") as f:
            f.write(image_bytes)
        from PIL import Image

        pil_image = Image.open(image_path).convert("RGB")
        logger.info(f"[Nano-Banana] Gateway image saved to {image_path}")
        return ImageOutput(fmt="pil", ext="png", data=pil_image)
