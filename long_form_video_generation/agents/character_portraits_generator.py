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
from tenacity import retry, stop_after_attempt
from interfaces import CharacterInScene, ImageOutput

from tools.image_generator.base import BaseImageGenerator
from utils.retry import after_func


prompt_template_front = """
Generate a full-body, front-view portrait of character {identifier} based on the following description, with a pure white background. The character should be centered in the image, occupying most of the frame. Gazing straight ahead. Standing with arms relaxed at sides. Natural expression.
Features: {features}
Style: {style}
"""

prompt_template_side = """
Generate a full-body, side-view portrait of character {identifier} with a pure white background. The character should be centered in the image, occupying most of the frame. Facing left. Standing with arms relaxed at sides.
CRITICAL: Must maintain EXACT visual consistency with these features:
{features}
Style: {style}
Pay special attention to clothing color, fabric patterns, hairstyle, and ornaments - they must match exactly.
"""

prompt_template_back = """
Generate a full-body, back-view portrait of character {identifier} with a pure white background. The character should be centered in the image, occupying most of the frame. No facial features should be visible.
CRITICAL: Must maintain EXACT visual consistency with these features:
{features}
Style: {style}
Pay special attention to clothing color, fabric patterns, hairstyle, and ornaments from the back - they must match exactly.
"""


class CharacterPortraitsGenerator:
    def __init__(
        self,
        image_generator: BaseImageGenerator,
    ):
        self.image_generator = image_generator

    @retry(stop=stop_after_attempt(3), after=after_func, reraise=True)
    async def generate_front_portrait(
        self,
        character: CharacterInScene,
        style: str,
    ) -> ImageOutput:
        features = (
            "(static) "
            + character.static_features
            + "; (dynamic) "
            + character.dynamic_features
        )
        prompt = prompt_template_front.format(
            identifier=character.identifier_in_scene,
            features=features,
            style=style,
        )
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            # size="512x512",
        )
        return image_output

    @retry(stop=stop_after_attempt(3), after=after_func, reraise=True)
    async def generate_side_portrait(
        self,
        character: CharacterInScene,
        front_image_path: str,
        style: str = "realistic_human",
    ) -> ImageOutput:
        # Include full character features to ensure consistency even if reference image is not used
        features = (
            "(static) "
            + character.static_features
            + "; (dynamic) "
            + character.dynamic_features
        )
        prompt = prompt_template_side.format(
            identifier=character.identifier_in_scene,
            features=features,
            style=style,
        )
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=[front_image_path],
            # size="1024x1024",
        )
        return image_output

    @retry(stop=stop_after_attempt(3), after=after_func, reraise=True)
    async def generate_back_portrait(
        self,
        character: CharacterInScene,
        front_image_path: str,
        style: str = "realistic_human",
    ) -> ImageOutput:
        # Include full character features to ensure consistency even if reference image is not used
        features = (
            "(static) "
            + character.static_features
            + "; (dynamic) "
            + character.dynamic_features
        )
        prompt = prompt_template_back.format(
            identifier=character.identifier_in_scene,
            features=features,
            style=style,
        )
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=[front_image_path],
            # size="512x512",
        )
        return image_output
