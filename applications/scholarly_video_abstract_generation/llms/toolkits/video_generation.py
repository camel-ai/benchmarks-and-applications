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

Sora
CAMEL BaseToolkit ()
"""

from pathlib import Path
from typing import Optional, List
import time

from camel.toolkits import BaseToolkit, FunctionTool
from tools import Sora


class VideoGenerationToolkit(BaseToolkit):
    """

     Sora API

     CAMEL BaseToolkit :
    -  BaseToolkit ()
    -  get_tools()  FunctionTool
    -
    """

    #
    MAX_RETRIES = 3
    RETRY_DELAY = 60
    TIMEOUT = 1800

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

        #  Sora
        self.sora = Sora(config_path=config_path)
        self.timeout = timeout or self.TIMEOUT

    def generate_video_with_sora(
        self,
        prompt: str,
        duration: int = 10,
        orientation: str = "landscape",
        size: str = "large",
    ) -> str:
        """
         Sora

         OpenAI  Sora 。
        ，、、。

        Args:
            prompt: ，。
                   ："，"
            duration: （），10。：5-10
            orientation: ，：
                        - "landscape": （，）
                        - "portrait": （）
            size: ，：
                 - "large": （）
                 - "medium":
                 - "small":

        Returns:
            str: URL。。

        Raises:
            RuntimeError: （API、）
            TimeoutError: （30）

        Note:
            - 5-15，
            - ，
            - 50-500
        """
        retry_count = 0
        last_error = None

        while retry_count < self.MAX_RETRIES:
            try:
                #  Sora
                video_url = self.sora.query(
                    prompt=prompt, timeout=self.timeout, check_interval=60
                )

                if video_url:
                    return video_url
                else:
                    raise RuntimeError("Sora returned None, generation may have failed")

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
                    delay = self.RETRY_DELAY * (2 ** (retry_count - 1))  #
                    print(
                        f"Sora generation failed (attempt {retry_count}/{self.MAX_RETRIES}): {e}"
                    )
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)

        #
        raise RuntimeError(
            f"Sora generation failed after {self.MAX_RETRIES} attempts: {last_error}"
        )

    def get_tools(self) -> List[FunctionTool]:
        """


         CAMEL BaseToolkit 。
         FunctionTool ， Agent 。

        Returns:
            List[FunctionTool]: CAMEL  FunctionTool
        """
        return [
            FunctionTool(self.generate_video_with_sora),
        ]
