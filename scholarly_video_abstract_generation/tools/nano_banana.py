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
from pathlib import Path
import requests
from typing import Optional
import yaml


class NanoBanana:
    """Parameters when called: img_path_lst, prompt, format_check."""

    def __init__(
        self, config_path: Path = Path("config.yml"), model: Optional[str] = None
    ):
        super().__init__()  # set attributes: cfg, logger, silent
        if config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                self.cfg: dict = yaml.safe_load(f)
        else:
            self.cfg = None

        # 从nano-banana配置块读取配置
        nano_cfg = self.cfg["nano-banana"]
        self.api_key = nano_cfg["API_KEY"]
        self.base_url = nano_cfg["BASE_URL"]

        if model is None:
            self.model = nano_cfg["T2I_MODEL"]
        else:
            self.model = model

        self.image_size = nano_cfg["IMAGE_SIZE"]
        self.image_quality = nano_cfg["IMAGE_QUALITY"]

        # API端点
        self.image_generation_url = f"{self.base_url}/v1/images/generations"

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def create_image(
        self,
        prompt: str,
        model: Optional[str] = None,
        size: Optional[str] = None,
        quality: Optional[str] = None,
        n: int = 1,
    ) -> Optional[str]:
        """
        创建图像（同步返回）

        Args:
            prompt: 图像生成提示词
            model: 模型名称，默认使用配置中的T2I_MODEL
            size: 图像尺寸（4x3, 3x4, 16x9, 9x16, 2x3, 3x2），默认使用配置值
            quality: 图像质量（low/standard/high），默认使用配置值
            n: 生成图像数量，默认1

        Returns:
            图像URL，如果生成失败则返回None
        """
        if model is None:
            model = self.model
        if size is None:
            size = self.image_size
        if quality is None:
            quality = self.image_quality

        payload = {
            "model": model,
            "prompt": prompt,
            "n": n,
            "size": size,
            "quality": quality,
        }

        try:
            print(f"Creating image with prompt: {prompt[:50]}...")
            response = requests.post(
                self.image_generation_url, headers=self.headers, json=payload
            )
            response.raise_for_status()
            data = response.json()

            # 解析响应格式：{"data": [{"url": "https://..."}]}
            if "data" in data and len(data["data"]) > 0:
                image_url = data["data"][0].get("url")
                if image_url:
                    print(f"Image created successfully: {image_url}")
                    return image_url
                else:
                    print(f"No URL in response: {data}")
                    return None
            else:
                print(f"Unexpected response format: {data}")
                return None

        except requests.exceptions.RequestException as e:
            print(f"Creating image failed: {e}")
            if hasattr(e, "response") and e.response is not None:
                try:
                    error_data = e.response.json()
                    print(f"Error response: {error_data}")
                except Exception:
                    print(f"Error response text: {e.response.text}")
            return None

    def query(self, prompt: str):
        """
        查询图像生成（同步接口，直接返回结果）

        Args:
            prompt: 图像生成提示词

        Returns:
            图像URL，如果生成失败则返回None
        """
        return self.create_image(prompt)
