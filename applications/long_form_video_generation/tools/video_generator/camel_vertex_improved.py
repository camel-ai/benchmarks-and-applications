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
Improved CAMEL Vertex AI Veo Video Generator Adapter

This adapter wraps CAMEL's VertexAIVeoToolkit with better error handling,
async support, and compatibility with ViMax's video generation interface.
"""

import asyncio
import logging
import os
from typing import Dict, List, Optional, Any

from tools.video_generator.base import BaseVideoGenerator, VideoGeneratorOutput

logger = logging.getLogger(__name__)


class CamelVertexVideoGeneratorImproved(BaseVideoGenerator):
    """
    Enhanced adapter for CAMEL's VertexAIVeoToolkit (Google Vertex AI Veo).

    Environment Variables Required:
        - GOOGLE_APPLICATION_CREDENTIALS: Path to service account JSON file
        - GOOGLE_CLOUD_PROJECT: (Optional) Google Cloud project ID

    Models Available:
        - veo-2.0-generate-001 (default)
        - veo-3.0-generate-preview
    """

    def __init__(
        self,
        project_id: Optional[str] = None,
        location: str = "us-central1",
        model_id: str = "veo-2.0-generate-001",
        duration: int = 5,
        aspect_ratio: str = "16:9",
        output_storage_uri: Optional[str] = None,
    ):
        """
        Initialize the CAMEL Vertex AI Veo Generator.

        Args:
            project_id: Google Cloud project ID (will use env var if not provided)
            location: GCP location (default: us-central1)
            model_id: Veo model to use (veo-2.0-generate-001 or veo-3.0-generate-preview)
            duration: Video duration in seconds (5-8)
            aspect_ratio: Video aspect ratio (16:9 or 9:16)
            output_storage_uri: Optional GCS URI to save videos
        """
        try:
            from camel_bridge.toolkits import get_camel_vertex_toolkit_class

            toolkit_cls = get_camel_vertex_toolkit_class()
            if toolkit_cls is None:
                raise RuntimeError(
                    "CAMEL VertexAIVeoToolkit is unavailable. "
                    "Make sure google-cloud-aiplatform is installed."
                )

            # Validate credentials
            credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
            if not credentials_path:
                raise ValueError(
                    "GOOGLE_APPLICATION_CREDENTIALS environment variable must be set. "
                    "Please set it to the path of your service account JSON file."
                )

            if not os.path.exists(credentials_path):
                raise FileNotFoundError(
                    f"Service account file not found: {credentials_path}"
                )

            # Store parameters
            self.toolkit_cls = toolkit_cls
            self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
            self.location = location
            self.model_id = model_id
            self.duration = duration
            self.aspect_ratio = aspect_ratio
            self.output_storage_uri = output_storage_uri

            if not self.project_id:
                raise ValueError(
                    "project_id must be provided or set via GOOGLE_CLOUD_PROJECT "
                    "environment variable"
                )

            logger.info(
                f"[CAMEL Vertex] Initialized with project={self.project_id}, "
                f"model={model_id}, duration={duration}s, aspect_ratio={aspect_ratio}"
            )

        except Exception as exc:
            logger.error(f"Failed to initialize CAMEL Vertex Video Generator: {exc}")
            raise RuntimeError(
                f"CAMEL Vertex Video Generator initialization failed: {exc}"
            ) from exc

    def _create_toolkit_instance(self):
        """Create a new toolkit instance (needed for each request)."""
        return self.toolkit_cls(
            project_id=self.project_id,
            location=self.location,
            model_id=self.model_id,
            output_storage_uri=self.output_storage_uri,
        )

    async def _run_toolkit_method(
        self, method_name: str, *args, **kwargs
    ) -> Dict[str, Any]:
        """Run a toolkit method in a thread pool."""

        def run_sync():
            toolkit = self._create_toolkit_instance()
            method = getattr(toolkit, method_name)
            return method(*args, **kwargs)

        return await asyncio.to_thread(run_sync)

    @staticmethod
    def _extract_video_url(response: Dict[str, Any]) -> Optional[str]:
        """Extract video URL from Vertex AI response."""
        if not response.get("success"):
            return None

        videos = response.get("videos", [])
        if not videos:
            return None

        first_video = videos[0]
        # Try different possible keys for video URI
        for key in ("videoUri", "assetUri", "uri", "gcsUri", "url"):
            value = first_video.get(key)
            if value:
                return value

        return None

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str],
    ) -> VideoGeneratorOutput:
        """
        Generate a video using CAMEL Vertex AI Veo toolkit.

        Args:
            prompt: Text description for video generation
            reference_image_paths: List of image paths (only first one is used)

        Returns:
            VideoGeneratorOutput with video URL and metadata
        """
        try:
            # Decide whether to use image-to-video or text-to-video
            if reference_image_paths and reference_image_paths[0]:
                logger.info(
                    f"[CAMEL Vertex] Generating video from image: "
                    f"{reference_image_paths[0]}"
                )
                response = await self._run_toolkit_method(
                    "generate_video_from_image",
                    reference_image_paths[0],
                    prompt,
                    response_count=1,
                    duration=self.duration,
                    aspect_ratio=self.aspect_ratio,
                )
            else:
                logger.info("[CAMEL Vertex] Generating video from text only")
                response = await self._run_toolkit_method(
                    "generate_video_from_text",
                    prompt,
                    response_count=1,
                    duration=self.duration,
                    aspect_ratio=self.aspect_ratio,
                )

            # Check for errors
            if not response.get("success"):
                error_msg = response.get("error", "Unknown error")
                raise RuntimeError(f"Vertex AI Veo generation failed: {error_msg}")

            # Extract video URL
            video_url = self._extract_video_url(response)
            if not video_url:
                raise RuntimeError(f"No video URL found in response: {response}")

            logger.info(f"[CAMEL Vertex] Video generated successfully: {video_url}")

            # Build metadata
            metadata = {
                "provider": "camel_vertex_ai_veo",
                "model_id": self.model_id,
                "project_id": self.project_id,
                "location": self.location,
                "duration": self.duration,
                "aspect_ratio": self.aspect_ratio,
            }
            metadata.update(response.get("metadata", {}))

            return VideoGeneratorOutput(
                fmt="url",
                ext="mp4",
                data=video_url,
                metadata=metadata,
            )

        except Exception as exc:
            logger.error(f"CAMEL Vertex video generation error: {exc}")
            raise RuntimeError(
                f"Failed to generate video with CAMEL Vertex: {exc}"
            ) from exc
