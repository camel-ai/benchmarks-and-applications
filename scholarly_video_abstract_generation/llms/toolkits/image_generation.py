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

NanoBanana
CAMEL BaseToolkit ()
"""

from pathlib import Path
from typing import Optional, List
import time

from camel.toolkits import BaseToolkit, FunctionTool
from tools import NanoBanana


class ImageGenerationToolkit(BaseToolkit):
    """

     NanoBanana  API

     CAMEL BaseToolkit :
    -  BaseToolkit ()
    -  get_tools()  FunctionTool
    -
    """

    #
    MAX_RETRIES = 3
    RETRY_DELAY = 10
    TIMEOUT = 120

    def __init__(
        self,
        config_path: Path,
        timeout: Optional[float] = None,
    ):
        """


        Args:
            config_path: （config.yml）
            timeout: （）
        """
        super().__init__()

        #  NanoBanana
        self.nano_banana = NanoBanana(config_path=config_path)
        self.timeout = timeout or self.TIMEOUT

    def generate_image(
        self, prompt: str, size: str = "16x9", quality: str = "low"
    ) -> str:
        """
        （）

         NanoBanana 。
         captioning ，。

        Args:
            prompt: ，。
                   ："，、"
            size: ，：
                 - "16x9": （，）
                 - "4x3":
                 - "1x1":
                 - "9x16":
            quality: ，：
                    - "low": （，）
                    - "standard":
                    - "high": （，）

        Returns:
            str: URL

        Raises:
            RuntimeError:
            TimeoutError:

        Note:
            - 10-60
            -
            -
        """
        retry_count = 0
        last_error = None

        while retry_count < self.MAX_RETRIES:
            try:
                #  NanoBanana
                image_url = self.nano_banana.query(prompt=prompt)

                if image_url:
                    return image_url
                else:
                    raise RuntimeError("NanoBanana returned None")

            except Exception as e:
                last_error = e
                retry_count += 1

                #
                error_msg = str(e).lower()

                #
                if any(
                    x in error_msg
                    for x in ["invalid api key", "quota exceeded", "permission denied"]
                ):
                    raise RuntimeError(f"Non-retriable error: {e}")

                #
                if retry_count < self.MAX_RETRIES:
                    delay = self.RETRY_DELAY * (2 ** (retry_count - 1))
                    print(
                        f"Image generation failed (attempt {retry_count}/{self.MAX_RETRIES}): {e}"
                    )
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)

        #
        raise RuntimeError(
            f"Image generation failed after {self.MAX_RETRIES} attempts: {last_error}"
        )

    def get_tools(self) -> List[FunctionTool]:
        """


         CAMEL BaseToolkit 。
         FunctionTool ， Agent 。

        Returns:
            List[FunctionTool]: CAMEL  FunctionTool
        """
        return [
            FunctionTool(self.generate_image),
        ]
