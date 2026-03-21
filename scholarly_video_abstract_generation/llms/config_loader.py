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
配置加载器
从 config.yml 加载配置并转换为 CAMEL 格式
"""

from pathlib import Path
from typing import Dict, Any
import yaml


class ConfigLoader:
    """配置加载和转换器"""

    def __init__(self, config_path: Path):
        """
        初始化配置加载器

        Args:
            config_path: config.yml 文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """加载 YAML 配置文件"""
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def get_model_config(self, model_name: str) -> Dict[str, Any]:
        """
        获取指定模型的配置

        Args:
            model_name: 模型名称，如 "GPT4_AZ", "GEMINI"

        Returns:
            CAMEL 格式的模型配置
        """
        if model_name not in self.config:
            raise ValueError(f"Model {model_name} not found in config")

        raw_config = self.config[model_name]

        # 转换为 CAMEL 格式
        camel_config = {
            "model_type": raw_config.get("MODEL", "gpt-4"),
            "api_key": raw_config.get("API_KEY"),
            "url": raw_config.get("BASE_URL"),  # CAMEL 使用 'url' 参数
            "max_tokens": raw_config.get("MAX_TOKENS", 4096),
            "temperature": raw_config.get("TEMPERATURE", 0.0),
        }

        # 处理 Azure 特有配置（如果存在）
        if "ENDPOINT" in raw_config and raw_config["ENDPOINT"]:
            camel_config["api_base"] = raw_config["ENDPOINT"]
            camel_config["api_version"] = raw_config.get("API_VERSION")

        return camel_config

    def get_tool_config(self, tool_name: str) -> Dict[str, Any]:
        """
        获取工具配置

        Args:
            tool_name: 工具名称，如 "sora", "alibaba"

        Returns:
            工具配置字典
        """
        if tool_name not in self.config:
            raise ValueError(f"Tool {tool_name} not found in config")

        return self.config[tool_name]

    def determine_model_platform(self, model_name: str) -> str:
        """
        判断模型平台类型

        Args:
            model_name: 模型名称

        Returns:
            CAMEL 的 model_platform 字符串

        Note:
            当前所有第三方 API 都使用 OpenAI 兼容接口
        """
        # 所有第三方 API 都使用 OpenAI 兼容模式
        return "openai_compatible"
