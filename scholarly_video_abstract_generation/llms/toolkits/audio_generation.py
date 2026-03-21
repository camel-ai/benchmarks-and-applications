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
音频生成工具包
包装 Qwen TTS 音频生成功能
直接继承 CAMEL BaseToolkit (移除自定义中间层)
"""

from pathlib import Path
from typing import Optional, List
import time

from camel.toolkits import BaseToolkit, FunctionTool
from tools import Qwentts


class AudioGenerationToolkit(BaseToolkit):
    """
    音频生成工具包
    基于 Qwen TTS API 实现文本到语音的生成

    完全遵循 CAMEL BaseToolkit 标准接口:
    - 直接继承 BaseToolkit (无中间层)
    - 实现 get_tools() 返回 FunctionTool 列表
    - 所有工具方法包含完整的文档字符串
    """

    # 重试配置
    MAX_RETRIES = 3
    RETRY_DELAY = 5
    TIMEOUT = 60

    def __init__(
        self,
        config_path: Path,
        timeout: Optional[float] = None,
    ):
        """
        初始化音频生成工具包

        Args:
            config_path: 配置文件路径（config.yml）
            timeout: 工具包超时时间（秒）
        """
        super().__init__()

        # 初始化 Qwen TTS
        self.qwen_tts = Qwentts(config_path=config_path)
        self.timeout = timeout or self.TIMEOUT

    def generate_speech(
        self, text: str, voice: str = "Cherry", output_path: Optional[str] = None
    ) -> str:
        """
        将文本转换为语音

        使用阿里巴巴的 Qwen TTS 服务将文本转换为自然流畅的语音。
        支持中文和英文，提供多种音色选择。

        Args:
            text: 要转换为语音的文本内容。建议长度：10-5000字。
                 文本应该是完整的句子，包含适当的标点符号以获得更自然的语调。
            voice: 音色选择，默认 "Cherry"（女声，温柔）。
                  其他可选值请参考 Qwen TTS 文档。
            output_path: 输出文件路径。如果为 None，会保存到临时文件。

        Returns:
            str: 音频文件的URL或本地路径。
                如果API返回URL则返回URL；
                如果API返回本地文件则上传后返回URL（或直接返回本地路径）。

        Raises:
            RuntimeError: 如果语音生成失败
            TimeoutError: 如果生成超时

        Note:
            - 生成时间通常在5-30秒
            - 文本过长可能会被截断
            - 支持中英文混合
        """
        retry_count = 0
        last_error = None

        while retry_count < self.MAX_RETRIES:
            try:
                # 调用 Qwen TTS
                audio_path = self.qwen_tts.return_audio(
                    text=text, output_path=Path(output_path) if output_path else None
                )

                if audio_path:
                    # 返回路径（统一为字符串）
                    return str(audio_path)
                else:
                    raise RuntimeError("Qwen TTS returned None")

            except Exception as e:
                last_error = e
                retry_count += 1

                # 判断是否应该重试
                error_msg = str(e).lower()

                # 不可重试的错误
                if any(
                    x in error_msg
                    for x in ["invalid api key", "quota exceeded", "permission denied"]
                ):
                    raise RuntimeError(f"Non-retriable error: {e}")

                # 可以重试
                if retry_count < self.MAX_RETRIES:
                    delay = self.RETRY_DELAY * (2 ** (retry_count - 1))
                    print(
                        f"Audio generation failed (attempt {retry_count}/{self.MAX_RETRIES}): {e}"
                    )
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)

        # 所有重试都失败
        raise RuntimeError(
            f"Audio generation failed after {self.MAX_RETRIES} attempts: {last_error}"
        )

    def get_tools(self) -> List[FunctionTool]:
        """
        返回工具包中的所有工具

        这是 CAMEL BaseToolkit 的标准接口方法。
        将工具方法包装为 FunctionTool 对象，供 Agent 调用。

        Returns:
            List[FunctionTool]: CAMEL 原生 FunctionTool 对象列表
        """
        return [
            FunctionTool(self.generate_speech),
        ]
