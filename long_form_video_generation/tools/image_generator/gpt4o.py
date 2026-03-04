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
from typing import List
from contextlib import ExitStack
from openai import OpenAI
from tools.image_generator.base import BaseImageGenerator
from interfaces.image_output import ImageOutput
from tenacity import retry, stop_after_attempt, wait_exponential
from PIL import Image

# https://platform.openai.com/docs/guides/image-generation?image-generation-model=gpt-image-1&api=image


class GPT4oImageGenerator(BaseImageGenerator):
    def __init__(
        self,
        api_key: str,
        base_url: str,
        api_version: str = "v1",
        model: str = "gpt-image-1",
        background: str = "auto",
    ):
        base_url = base_url.rstrip("/") + f"/{api_version}"
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.background = background

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def generate_single_image(
        self,
        prompt: str = None,
        reference_image_paths: List[str] = [],
        size: str = "auto",
    ) -> ImageOutput:
        """
        Args:
            model: The model to use for image generation

            prompt: The text prompt to guide the image generation. The maximum length is 32000 characters for gpt-image-1.

            image_paths: A list of image file paths to use as input for the image generation

            num_generated_images: The number of images to generate. Must be between 1 and 10.

            background: Must be one of `transparent`, `opaque` or `auto` (default value). When `auto` is used, the model will automatically determine the best background for the image.

            size: Must be one of `1024x1024`, `1536x1024` (landscape), `1024x1536` (portrait), or `auto` (default value) for `gpt-image-1`
        """

        logging.info(f"Calling {self.model} to generate images")

        valid_reference_paths = []
        for path in reference_image_paths:
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                logging.warning(
                    f"Skipping invalid reference image (missing or empty): {path}"
                )
                continue
            try:
                with Image.open(path) as img:
                    img.verify()
                valid_reference_paths.append(path)
            except Exception as exc:
                logging.warning(f"Skipping unreadable reference image {path}: {exc}")
                continue

        if len(valid_reference_paths) == 0:
            response = self.client.images.generate(
                model=self.model,
                prompt=prompt,
                n=1,
                response_format="b64_json",
                size=size,
                background=self.background,
            )
        else:
            # For `gpt-image-1`, each image should be a `png`, `webp`, or `jpg` file less than 50MB. You can provide up to 16 images.

            # check image file types and sizes
            if len(valid_reference_paths) > 16:
                raise ValueError(
                    "Too many images provided. Please provide up to 16 images."
                )

            for image_path in valid_reference_paths:
                if not image_path.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    raise ValueError(f"Invalid image file type: {image_path}")
                if os.path.getsize(image_path) > 50 * 1024 * 1024:
                    raise ValueError(f"Image file too large: {image_path}")

            with ExitStack() as stack:
                image_files = [
                    stack.enter_context(open(image_path, "rb"))
                    for image_path in valid_reference_paths
                ]
                response = self.client.images.edit(
                    model=self.model,
                    prompt=prompt,
                    image=image_files,
                    n=1,
                    response_format="b64_json",
                    size=size,
                    background=self.background,
                )

        image_data = response.data[0]
        if getattr(image_data, "b64_json", None):
            return ImageOutput(fmt="b64", ext="png", data=image_data.b64_json)
        if getattr(image_data, "url", None):
            # Some providers only return a URL even when response_format=b64_json is requested.
            logging.warning(
                "Image API returned URL instead of base64; falling back to downloading the image."
            )
            return ImageOutput(fmt="url", ext="png", data=image_data.url)
        raise ValueError(f"No image payload returned from image API: {image_data}")
