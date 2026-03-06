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
from typing import Any, Dict, List, Literal, Optional, Union
from PIL import Image

from utils.video import download_video


class VideoGeneratorOutput:
    fmt: Literal["url"]
    ext: str = "mp4"
    data: Union[str, Image.Image]
    metadata: Dict[str, Any]

    def __init__(
        self,
        fmt: Literal["url"],
        ext: str,
        data: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.fmt = fmt
        self.ext = ext
        self.data = data
        self.metadata = metadata or {}

    def save_url(self, path: str) -> None:
        """Download and save a video from a URL to the specified path.

        Args:
            path (str): Path where the video will be saved.

        Raises:
            RuntimeError: If download fails after all retries.
        """
        try:
            download_video(self.data, path)
        except Exception as exc:
            import logging

            logging.error(
                f"[Video Download] Failed to download video from {self.data}: {exc}"
            )
            logging.error("[Video Download] Possible causes:")
            logging.error("  1. Network firewall blocking videos.openai.com")
            logging.error(
                "  2. No proxy configured (set HTTP_PROXY/HTTPS_PROXY environment variables)"
            )
            logging.error("  3. Videos.openai.com is unreachable from your region")
            logging.error("[Video Download] To fix: Set up HTTP/HTTPS proxy or use VPN")
            raise RuntimeError(f"Video download failed: {exc}") from exc

    def save(self, path: str) -> None:
        save_func = getattr(self, f"save_{self.fmt}")
        save_func(path)


class BaseVideoGenerator:
    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str],
    ) -> VideoGeneratorOutput:
        """
        prompt: str
            The text prompt to guide video generation.
        reference_image_paths: List[str]
            List of file paths to reference images that guide the video generation.
            If length is 1, use first frame to video (ff2v) model to generate video.
            If length is 2, use first and last frame to video (flf2v) model to generate video.

        Returns:
            VideoGeneratorOutput: The generated video output, including format, extension, and data.
        """

        raise NotImplementedError

    async def generate_multiple_videos_from_one_prompt(
        self,
        prompt: str,
        reference_image_paths: List[str],
        num_videos: int,
        **kwargs,
    ) -> List[VideoGeneratorOutput]:
        tasks = [
            self.generate_single_video(prompt, reference_image_paths, **kwargs)
            for _ in range(num_videos)
        ]
        output_videos = await asyncio.gather(*tasks)
        return output_videos

    async def generate_multiple_videos_from_multiple_prompts(
        self,
        prompts: List[List[str]],
        reference_image_paths: List[List[str]],
        num_videos_per_prompt: int = 1,
        **kwargs,
    ) -> List[List[VideoGeneratorOutput]]:
        tasks = [
            self.generate_multiple_videos_from_one_prompt(
                prompt, ref_image, num_videos=num_videos_per_prompt, **kwargs
            )
            for prompt, ref_image in zip(prompts, reference_image_paths)
        ]
        output_videos = await asyncio.gather(*tasks)
        return output_videos
