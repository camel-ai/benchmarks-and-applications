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
Configuration module for CAMEL Deep Research.

All sensitive credentials are loaded from environment variables.
Set the following environment variables before running:

    export AZURE_OPENAI_API_KEY="your-azure-openai-api-key"
    export AZURE_OPENAI_BASE_URL="https://your-endpoint.openai.azure.com/"
    export AZURE_API_VERSION="2025-04-01-preview"
    export AZURE_DEPLOYMENT_NAME="gpt-4.1"
    export AZURE_MODEL_TYPE="gpt-4.1"
    export JINA_API_KEY="your-jina-api-key"
"""

import os


def get_env_or_raise(key: str, default: str = None) -> str:
    """Get environment variable or raise an error if not set."""
    value = os.environ.get(key, default)
    if value is None:
        raise EnvironmentError(
            f"Environment variable '{key}' is not set. "
            f"Please set it before running the script."
        )
    return value


# ==================== Azure OpenAI Configuration ====================
AZURE_OPENAI_CONFIG = {
    "api_key": get_env_or_raise("AZURE_OPENAI_API_KEY"),
    "base_url": get_env_or_raise("AZURE_OPENAI_BASE_URL"),
    "model_type": get_env_or_raise("AZURE_MODEL_TYPE", "gpt-4.1"),
    "api_version": get_env_or_raise("AZURE_API_VERSION", "2025-04-01-preview"),
    "azure_deployment_name": get_env_or_raise("AZURE_DEPLOYMENT_NAME", "gpt-4.1"),
}

# ==================== Jina Search API Configuration ====================
JINA_API_KEY = get_env_or_raise("JINA_API_KEY")

# ==================== Output Configuration ====================
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./outputs")
