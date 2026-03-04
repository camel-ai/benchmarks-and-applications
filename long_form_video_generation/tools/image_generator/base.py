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
from typing import List, Optional


from interfaces.image_output import ImageOutput


class BaseImageGenerator:
    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        size: Optional[str] = None,
    ) -> ImageOutput:
        """
        prompt: str
            The text prompt to generate the image.

        reference_image_paths: List[str]
            List of paths to reference images. If provided, the model will use these images as references for generation. If empty, the model will generate an image based solely on the text prompt.

        size: Optional[str]
            The desired size of the generated image. For example, 1280x720 (width x height).

        """
        pass

    async def generate_multiple_images_from_one_prompt(
        self,
        prompt: str,
        reference_image_paths: List[str],
        num_images: int,
        **kwargs,
    ) -> List[ImageOutput]:
        tasks = [
            self.generate_single_image(prompt, reference_image_paths, **kwargs)
            for _ in range(num_images)
        ]
        output_images = await asyncio.gather(*tasks)
        return output_images

    async def generate_multiple_images_from_multiple_prompts(
        self,
        prompts: List[List[str]],
        reference_image_paths: List[List[str]],
        num_images_per_prompt: int = 1,
        **kwargs,
    ) -> List[List[ImageOutput]]:
        tasks = [
            self.generate_multiple_images_from_one_prompt(
                prompt, ref_image, num_images=num_images_per_prompt, **kwargs
            )
            for prompt, ref_image in zip(prompts, reference_image_paths)
        ]
        output_images = await asyncio.gather(*tasks)
        return output_images
