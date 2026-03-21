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
视频生成工具包
包装 Sora 视频生成功能
直接继承 CAMEL BaseToolkit (移除自定义中间层)
"""

from pathlib import Path
from typing import Optional, List
import time

from camel.toolkits import BaseToolkit, FunctionTool
from tools import Sora


class VideoGenerationToolkit(BaseToolkit):
    """
    视频生成工具包
    基于 Sora API 实现文本到视频的生成

    完全遵循 CAMEL BaseToolkit 标准接口:
    - 直接继承 BaseToolkit (无中间层)
    - 实现 get_tools() 返回 FunctionTool 列表
    - 所有工具方法包含完整的文档字符串
    """

    # 重试配置
    MAX_RETRIES = 3
    RETRY_DELAY = 60
    TIMEOUT = 1800

    def __init__(
        self,
        config_path: Path,
        timeout: Optional[float] = None,
    ):
        """
        初始化视频生成工具包

        Args:
            config_path: 配置文件路径（config.yml）
            timeout: 工具包超时时间（秒）
        """
        super().__init__()

        # 初始化 Sora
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
        使用 Sora 生成视频

        这个函数使用 OpenAI 的 Sora 模型根据文本提示生成视频。
        适用于一般场景的视频生成，如风景、人物、动作等。

        Args:
            prompt: 视频生成提示词，应该包含详细的场景描述和视觉风格。
                   例如："一个展示机器学习训练过程的动画，包含神经网络结构和数据流动"
            duration: 视频时长（秒），默认10秒。范围：5-10秒
            orientation: 视频方向，可选值：
                        - "landscape": 横向（默认，适合大多数场景）
                        - "portrait": 竖向（适合手机观看）
            size: 视频尺寸，可选值：
                 - "large": 高清（默认）
                 - "medium": 中等
                 - "small": 标清

        Returns:
            str: 生成的视频URL。如果生成失败会抛出异常。

        Raises:
            RuntimeError: 如果视频生成失败（API错误、内容违规等）
            TimeoutError: 如果生成超时（超过30分钟）

        Note:
            - 生成时间通常需要5-15分钟，请耐心等待
            - 如果提示词包含敏感内容，可能会被拒绝
            - 建议提示词长度在50-500字之间
        """
        retry_count = 0
        last_error = None

        while retry_count < self.MAX_RETRIES:
            try:
                # 调用 Sora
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
                    delay = self.RETRY_DELAY * (2 ** (retry_count - 1))  # 指数退避
                    print(
                        f"Sora generation failed (attempt {retry_count}/{self.MAX_RETRIES}): {e}"
                    )
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)

        # 所有重试都失败
        raise RuntimeError(
            f"Sora generation failed after {self.MAX_RETRIES} attempts: {last_error}"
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
            FunctionTool(self.generate_video_with_sora),
        ]
