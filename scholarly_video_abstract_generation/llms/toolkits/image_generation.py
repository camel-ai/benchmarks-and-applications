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
图像生成工具包
包装 NanoBanana 图像生成功能
直接继承 CAMEL BaseToolkit (移除自定义中间层)
"""

from pathlib import Path
from typing import Optional, List
import time

from camel.toolkits import BaseToolkit, FunctionTool
from tools import NanoBanana


class ImageGenerationToolkit(BaseToolkit):
    """
    图像生成工具包
    基于 NanoBanana 图像生成 API 实现文本到图像的生成

    完全遵循 CAMEL BaseToolkit 标准接口:
    - 直接继承 BaseToolkit (无中间层)
    - 实现 get_tools() 返回 FunctionTool 列表
    - 所有工具方法包含完整的文档字符串
    """

    # 重试配置
    MAX_RETRIES = 3
    RETRY_DELAY = 10
    TIMEOUT = 120

    def __init__(
        self,
        config_path: Path,
        timeout: Optional[float] = None,
    ):
        """
        初始化图像生成工具包

        Args:
            config_path: 配置文件路径（config.yml）
            timeout: 工具包超时时间（秒）
        """
        super().__init__()

        # 初始化 NanoBanana
        self.nano_banana = NanoBanana(config_path=config_path)
        self.timeout = timeout or self.TIMEOUT

    def generate_image(
        self, prompt: str, size: str = "16x9", quality: str = "low"
    ) -> str:
        """
        生成图像（用于字幕场景）

        使用 NanoBanana 模型根据文本提示生成图像。
        主要用于 captioning 风格的场景，生成带文字说明的静态图像。

        Args:
            prompt: 图像生成提示词，应该描述想要的视觉内容。
                   例如："一张展示神经网络结构的图示，包含输入层、隐藏层和输出层"
            size: 图像尺寸，可选值：
                 - "16x9": 宽屏（默认，适合视频）
                 - "4x3": 标准
                 - "1x1": 正方形
                 - "9x16": 竖屏
            quality: 图像质量，可选值：
                    - "low": 低质量（默认，生成快）
                    - "standard": 标准质量
                    - "high": 高质量（生成慢，成本高）

        Returns:
            str: 生成的图像URL

        Raises:
            RuntimeError: 如果图像生成失败
            TimeoutError: 如果生成超时

        Note:
            - 生成时间通常在10-60秒
            - 图像会自动下载到本地并返回路径
            - 适合静态场景的图像生成
        """
        retry_count = 0
        last_error = None

        while retry_count < self.MAX_RETRIES:
            try:
                # 调用 NanoBanana
                image_url = self.nano_banana.query(prompt=prompt)

                if image_url:
                    return image_url
                else:
                    raise RuntimeError("NanoBanana returned None")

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
                        f"Image generation failed (attempt {retry_count}/{self.MAX_RETRIES}): {e}"
                    )
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)

        # 所有重试都失败
        raise RuntimeError(
            f"Image generation failed after {self.MAX_RETRIES} attempts: {last_error}"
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
            FunctionTool(self.generate_image),
        ]
