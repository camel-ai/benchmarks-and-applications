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
from typing import List, Optional

from camel_bridge.toolkits import get_camel_image_toolkit_class
from interfaces import ImageOutput
from tools.image_generator.base import BaseImageGenerator


class CamelImageGenerator(BaseImageGenerator):
    """
    Adapter that wraps CAMEL's ImageGenToolkit so we can reuse the same image
    generation logic without going through ViMax's LLM prompts. This generator
    requires access to models supported by ImageGenToolkit (OpenAI or GROK),
    driven by OPENAI_API_KEY / XAI_API_KEY environment variables.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        size: Optional[str] = None,
        quality: Optional[str] = None,
        working_directory: Optional[str] = None,
    ):
        toolkit_cls = get_camel_image_toolkit_class()
        if toolkit_cls is None:
            raise RuntimeError("CAMEL ImageGenToolkit is unavailable.")

        init_kwargs = {}
        if model:
            init_kwargs["model"] = model
        if size:
            init_kwargs["size"] = size
        if quality:
            init_kwargs["quality"] = quality
        if working_directory:
            init_kwargs["working_directory"] = working_directory

        self.toolkit = toolkit_cls(**init_kwargs)
        logging.info(
            "[Camel] Image generator initialized with model %s",
            getattr(self.toolkit, "model", "unknown"),
        )

    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: Optional[List[str]] = None,
        size: Optional[str] = None,
    ) -> ImageOutput:
        """
        The CAMEL toolkit does not natively support multi-image references.
        We simply append the descriptions to the prompt. If size is provided,
        temporarily override the toolkit setting.
        """

        if reference_image_paths:
            prompt_prefix = "\n".join(
                f"Reference {idx}: {path}"
                for idx, path in enumerate(reference_image_paths)
            )
            prompt = f"{prompt_prefix}\n{prompt}"

        image_name = "camel_image.png"

        async def run_tool():
            kwargs = {"prompt": prompt, "image_name": image_name}
            if size:
                kwargs["size"] = size
            return self.toolkit.generate_image(**kwargs)

        await asyncio.to_thread(run_tool)

        from pathlib import Path

        output_dir = Path(self.toolkit.working_directory or ".")
        image_path = output_dir / image_name
        if not image_path.exists():
            raise RuntimeError(
                f"CAMEL image toolkit did not produce expected file: {image_path}"
            )
        from PIL import Image

        pil_image = Image.open(image_path).convert("RGB")
        return ImageOutput(fmt="pil", ext="png", data=pil_image)
