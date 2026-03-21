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

Qwen TTS
CAMEL BaseToolkit ()
"""

from pathlib import Path
from typing import Optional, List
import time

from camel.toolkits import BaseToolkit, FunctionTool
from tools import Qwentts


class AudioGenerationToolkit(BaseToolkit):
    """

     Qwen TTS API

     CAMEL BaseToolkit :
    -  BaseToolkit ()
    -  get_tools()  FunctionTool
    -
    """

    #
    MAX_RETRIES = 3
    RETRY_DELAY = 5
    TIMEOUT = 60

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

        #  Qwen TTS
        self.qwen_tts = Qwentts(config_path=config_path)
        self.timeout = timeout or self.TIMEOUT

    def generate_speech(
        self, text: str, voice: str = "Cherry", output_path: Optional[str] = None
    ) -> str:
        """


         Qwen TTS 。
        ，。

        Args:
            text: 。：10-5000。
                 ，。
            voice: ， "Cherry"（，）。
                   Qwen TTS 。
            output_path: 。 None，。

        Returns:
            str: URL。
                APIURLURL；
                APIURL（）。

        Raises:
            RuntimeError:
            TimeoutError:

        Note:
            - 5-30
            -
            -
        """
        retry_count = 0
        last_error = None

        while retry_count < self.MAX_RETRIES:
            try:
                #  Qwen TTS
                audio_path = self.qwen_tts.return_audio(
                    text=text, output_path=Path(output_path) if output_path else None
                )

                if audio_path:
                    # （）
                    return str(audio_path)
                else:
                    raise RuntimeError("Qwen TTS returned None")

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
                        f"Audio generation failed (attempt {retry_count}/{self.MAX_RETRIES}): {e}"
                    )
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)

        #
        raise RuntimeError(
            f"Audio generation failed after {self.MAX_RETRIES} attempts: {last_error}"
        )

    def get_tools(self) -> List[FunctionTool]:
        """


         CAMEL BaseToolkit 。
         FunctionTool ， Agent 。

        Returns:
            List[FunctionTool]: CAMEL  FunctionTool
        """
        return [
            FunctionTool(self.generate_speech),
        ]
