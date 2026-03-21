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

config.yml  CAMEL
"""

from pathlib import Path
from typing import Dict, Any
import yaml


class ConfigLoader:
    """"""

    def __init__(self, config_path: Path):
        """


        Args:
            config_path: config.yml
        """
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """YAML"""
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def get_model_config(self, model_name: str) -> Dict[str, Any]:
        """


        Args:
            model_name: ， "GPT4_AZ", "GEMINI"

        Returns:
            CAMEL
        """
        if model_name not in self.config:
            raise ValueError(f"Model {model_name} not found in config")

        raw_config = self.config[model_name]

        #  CAMEL
        camel_config = {
            "model_type": raw_config.get("MODEL", "gpt-4"),
            "api_key": raw_config.get("API_KEY"),
            "url": raw_config.get("BASE_URL"),  # CAMEL  'url'
            "max_tokens": raw_config.get("MAX_TOKENS", 4096),
            "temperature": raw_config.get("TEMPERATURE", 0.0),
        }

        #  Azure （）
        if "ENDPOINT" in raw_config and raw_config["ENDPOINT"]:
            camel_config["api_base"] = raw_config["ENDPOINT"]
            camel_config["api_version"] = raw_config.get("API_VERSION")

        return camel_config

    def get_tool_config(self, tool_name: str) -> Dict[str, Any]:
        """


        Args:
            tool_name: ， "sora", "alibaba"

        Returns:

        """
        if tool_name not in self.config:
            raise ValueError(f"Tool {tool_name} not found in config")

        return self.config[tool_name]

    def determine_model_platform(self, model_name: str) -> str:
        """


        Args:
            model_name:

        Returns:
            CAMEL  model_platform

        Note:
             API  OpenAI
        """
        #  API  OpenAI
        return "openai_compatible"
