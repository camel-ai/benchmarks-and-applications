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
import asyncio
import logging
from typing import Dict, List, Optional

from camel_bridge.toolkits import get_camel_vertex_toolkit_class
from tools.video_generator.base import BaseVideoGenerator, VideoGeneratorOutput


class CamelVertexVideoGenerator(BaseVideoGenerator):
    """
    Thin adapter around CAMEL's VertexAIVeoToolkit. This generator requires
    Google Cloud credentials (GOOGLE_APPLICATION_CREDENTIALS) and an optional
    GOOGLE_CLOUD_PROJECT environment variable. When the toolkit cannot be
    imported or initialized, instantiation will raise RuntimeError.
    """

    def __init__(
        self,
        project_id: Optional[str] = None,
        location: str = "us-central1",
        model_id: str = "veo-2.0-generate-001",
        duration: int = 5,
        aspect_ratio: str = "16:9",
    ):
        self.toolkit_cls = get_camel_vertex_toolkit_class()
        if self.toolkit_cls is None:
            raise RuntimeError("CAMEL VertexAIVeoToolkit is unavailable.")
        self.project_id = project_id
        self.location = location
        self.model_id = model_id
        self.duration = duration
        self.aspect_ratio = aspect_ratio

    async def _run_toolkit(self, method_name: str, *args, **kwargs) -> Dict[str, any]:
        toolkit = self.toolkit_cls(
            project_id=self.project_id,
            location=self.location,
            model_id=self.model_id,
        )
        method = getattr(toolkit, method_name)
        return await asyncio.to_thread(method, *args, **kwargs)

    @staticmethod
    def _extract_video_url(entry: Dict[str, any]) -> Optional[str]:
        for key in ("videoUri", "assetUri", "uri", "gcsUri", "url"):
            value = entry.get(key)
            if value:
                return value
        return None

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str],
    ) -> VideoGeneratorOutput:
        if reference_image_paths:
            logging.info(
                "[Camel] Generating video via VertexAIVeoToolkit (image+text)."
            )
            response = await self._run_toolkit(
                "generate_video_from_image",
                reference_image_paths[0],
                text_prompt=prompt,
                duration=self.duration,
                aspect_ratio=self.aspect_ratio,
            )
        else:
            logging.info("[Camel] Generating video via VertexAIVeoToolkit (text only).")
            response = await self._run_toolkit(
                "generate_video_from_text",
                text_prompt=prompt,
                duration=self.duration,
                aspect_ratio=self.aspect_ratio,
            )

        if not response.get("success"):
            raise RuntimeError(f"CAMEL Vertex toolkit failed: {response.get('error')}")

        videos = response.get("videos") or []
        if not videos:
            raise RuntimeError("CAMEL Vertex toolkit returned no video payload.")
        video_url = self._extract_video_url(videos[0])
        if not video_url:
            raise RuntimeError("Unable to locate video URL in CAMEL toolkit response.")

        metadata = {
            "provider": "camel_vertex",
            "model_id": self.model_id,
            "location": self.location,
        }
        metadata.update(response.get("metadata") or {})
        return VideoGeneratorOutput(
            fmt="url", ext="mp4", data=video_url, metadata=metadata
        )
