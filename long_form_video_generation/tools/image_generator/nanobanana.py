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
import logging
import asyncio
import aiohttp
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from typing import List, Optional
from utils.image import pil_to_b64
import json
from tools.image_generator.base import BaseImageGenerator
from interfaces.image_output import ImageOutput
from tenacity import retry, stop_after_attempt
import base64

# https://yunwu.apifox.cn/api-341952136
# only for fal-ai nano-banana model


class NanoBananaImageGenerator(BaseImageGenerator):
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "nano-banana",
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._resolved_endpoint = None

    ENDPOINT_PROFILES = [
        {
            "name": "root",
            "create_path": "/fal-ai/nano-banana",
            "edit_path": "/fal-ai/nano-banana/edit",
            "status_template": "/fal-ai/auto/requests/{task_id}",
        },
        {
            "name": "v3",
            "create_path": "/v3/ai/fal-ai/nano-banana",
            "edit_path": "/v3/ai/fal-ai/nano-banana/edit",
            "status_template": "/v3/ai/fal-ai/auto/requests/{task_id}",
        },
    ]

    def _build_endpoint_cycle(self):
        if self._resolved_endpoint is not None:
            profiles = [self._resolved_endpoint] + [
                profile
                for profile in self.ENDPOINT_PROFILES
                if profile["name"] != self._resolved_endpoint["name"]
            ]
        else:
            profiles = list(self.ENDPOINT_PROFILES)
        return profiles

    async def _generate_single_image(
        self,
        prompt,
        reference_images_b64: List[str] = [],
    ):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        selected_profile = None
        task_id = None

        used_reference_images = False

        for profile in self._build_endpoint_cycle():
            candidate_paths = []
            if reference_images_b64:
                candidate_paths.append(
                    {"path": profile["edit_path"], "use_images": True}
                )
            candidate_paths.append(
                {"path": profile["create_path"], "use_images": False}
            )

            for candidate in candidate_paths:
                url = f"{self.base_url}{candidate['path']}"

                payload = {
                    "prompt": prompt,
                    "num_images": 1,
                    "output_format": "png",
                }
                if candidate["use_images"] and reference_images_b64:
                    payload["image_urls"] = reference_images_b64

                while True:
                    try:
                        async with aiohttp.ClientSession() as session:
                            async with session.post(
                                url, headers=headers, json=payload
                            ) as response:
                                raw_text = await response.text()
                                content_type = response.headers.get("Content-Type", "")

                                if "application/json" not in content_type:
                                    logging.error(
                                        "Received non-JSON response when creating image task (%s): %s",
                                        content_type,
                                        raw_text[:500],
                                    )
                                    break  # try next candidate or profile
                                response_json = json.loads(raw_text)
                                logging.debug(
                                    "Image create response JSON: %s", response_json
                                )

                                if response.status == 503 and candidate["use_images"]:
                                    logging.error(
                                        "Image create request returned 503 (service unavailable) for endpoint %s: %s",
                                        url,
                                        response_json,
                                    )
                                    break  # try next candidate (fallback without images)

                                if response.status != 200:
                                    logging.error(
                                        "Image create request failed with status %s: %s",
                                        response.status,
                                        response_json,
                                    )
                                    raise RuntimeError(
                                        "Image generation task creation failed."
                                    )

                                task_id = response_json.get(
                                    "request_id"
                                ) or response_json.get("id")
                                if not task_id:
                                    logging.error(
                                        "Image create response missing task id: %s",
                                        response_json,
                                    )
                                    raise RuntimeError(
                                        "Image generation response missing task id."
                                    )
                    except Exception as e:
                        logging.error(
                            f"Error occurred while creating image generation task: {e}"
                        )
                        await asyncio.sleep(2)
                        continue

                    selected_profile = profile
                    used_reference_images = candidate["use_images"] and bool(
                        reference_images_b64
                    )
                    self._resolved_endpoint = profile
                    break

                if selected_profile is not None and task_id is not None:
                    if not used_reference_images and reference_images_b64:
                        logging.warning(
                            "Falling back to image generation without reference images due to endpoint limitations."
                        )
                    break

            if selected_profile is not None and task_id is not None:
                break
        else:
            raise RuntimeError(
                "Failed to create image generation task with all known endpoints."
            )

        status_path = selected_profile["status_template"].format(task_id=task_id)
        status_url = f"{self.base_url}{status_path}"
        status_headers = {
            "Authorization": f"Bearer {self.api_key}",
        }

        while True:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(
                        status_url, headers=status_headers
                    ) as response:
                        raw_text = await response.text()
                        content_type = response.headers.get("Content-Type", "")
                        if "application/json" not in content_type:
                            logging.error(
                                "Received non-JSON response when querying image task (%s): %s",
                                content_type,
                                raw_text[:500],
                            )
                            raise RuntimeError(
                                "Unexpected content type when querying image task."
                            )
                        response_json = json.loads(raw_text)
                        logging.debug("Image status response JSON: %s", response_json)
            except Exception as e:
                logging.error(
                    f"Error occurred while querying image generation task: {e}"
                )
                await asyncio.sleep(2)
                continue

            status = response_json.get("status")
            if status and status != "completed":
                logging.info(f"Image generation task status: {status}")
                await asyncio.sleep(2)
                continue

            if "images" not in response_json:
                raise ValueError(
                    f"No image generated. The response is: {response_json}"
                )

            image_url = response_json["images"][0]["url"]
            return image_url

    @retry(
        stop=stop_after_attempt(3),
        after=lambda retry_state: logging.warning(
            f"Retrying generate_single_image due to error: {retry_state.outcome.exception()}"
        ),
    )
    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        size: Optional[str] = None,
    ) -> ImageOutput:
        logging.info(f"Calling {self.model} to generate image.")

        reference_images_b64 = []
        for path in reference_image_paths:
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                logging.warning(
                    f"Skipping invalid reference image (missing or empty): {path}"
                )
                continue
            try:
                reference_images_b64.append(self._image_path_to_compact_b64(path))
            except UnidentifiedImageError:
                logging.warning(f"Skipping unreadable reference image: {path}")
            except Exception as exc:
                logging.warning(
                    f"Skipping reference image due to unexpected error ({path}): {exc}"
                )

        image_url = await self._generate_single_image(
            prompt=prompt,
            reference_images_b64=reference_images_b64,
        )

        # The area of the generated image must be nearly or equal to 1024*1024
        # We can control the aspect ratio by redrawing the image on a white board
        if size is not None:
            #  redraw the image on a white board
            target_width, target_height = map(int, size.split("x"))
            blank_image = Image.new(
                "RGB", (target_width, target_height), (255, 255, 255)
            )

            reference_images_b64 = [image_url, pil_to_b64(blank_image)]
            prompt = "Redraw the content of Figure 1 onto Figure 2, add content to Figure 1 to fit the aspect ratio of Figure 2, completely clear the content of Figure 2, and only retain the aspect ratio of Figure 2. The generated image is free from any black borders, white borders, frames, or similar elements. If the content is not enough, you can add more details to the content of Figure 1, but the style and content should be consistent with Figure 1."
            image_url = await self._generate_single_image(
                prompt=prompt,
                reference_images_b64=reference_images_b64,
            )
            logging.info("Redraw completed.")

        return ImageOutput(fmt="url", ext="png", data=image_url)

    def _image_path_to_compact_b64(self, path: str) -> str:
        with Image.open(path) as image:
            image = image.convert("RGB")
            max_side = max(image.size)
            target_max_side = 960
            if max_side > target_max_side:
                scale = target_max_side / max_side
                new_size = (
                    max(1, int(image.width * scale)),
                    max(1, int(image.height * scale)),
                )
                image = image.resize(new_size, Image.LANCZOS)

            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=85, optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{encoded}"
