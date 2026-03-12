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
Model factory for creating CAMEL models with flexible configuration.

Supports multiple model providers via LiteLLM for maximum compatibility.
"""

import os
from pathlib import Path
from typing import Optional, List

from dotenv import load_dotenv
from camel.models import ModelFactory
from camel.types import ModelPlatformType
from camel.configs import LiteLLMConfig

# Load .env from project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)


def create_model(
    model_type: str = None,
    temperature: float = 0.2,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    **kwargs,
):
    """
    Create a CAMEL model instance using LiteLLM for universal compatibility.

    Works with OpenAI, Ollama, Anthropic, and any LiteLLM-supported provider.

    Args:
        model_type: The model type (e.g., "gpt-4o-mini", "ollama/llama2")
        temperature: Temperature for generation
        api_key: Optional API key (defaults to environment variable)
        base_url: Optional base URL for custom endpoints
        **kwargs: Additional configuration options

    Returns:
        A configured CAMEL model instance
    """
    # Get model from environment if not specified
    if model_type is None:
        model_type = os.getenv("DEFAULT_LLM", "gpt-4o-mini")

    # Get base URL from environment if not specified
    if base_url is None:
        base_url = os.getenv("OPENAI_BASE_URL", None)

    # Set API key as environment variable if provided
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    # Build config
    config_dict = LiteLLMConfig(temperature=temperature, **kwargs).as_dict()

    # Add base URL to config if provided
    if base_url:
        config_dict["api_base"] = base_url

    # Use LiteLLM platform for universal compatibility
    model = ModelFactory.create(
        model_platform=ModelPlatformType.LITELLM,
        model_type=model_type,
        model_config_dict=config_dict,
    )

    return model


def get_model_manager(
    models: Optional[List] = None,
    scheduling_strategy: str = "round_robin",
):
    """
    Create a ModelManager for load balancing across multiple models.

    Args:
        models: List of model instances to manage
        scheduling_strategy: Strategy for model selection ("round_robin" or custom)

    Returns:
        A configured ModelManager instance
    """
    try:
        from camel.models import ModelManager
    except ImportError:
        raise ImportError(
            "ModelManager not available in this version of CAMEL. "
            "Please update to the latest version."
        )

    if models is None:
        # Create default models
        models = [
            create_model(model_type="gpt-4o-mini", temperature=0.0),
        ]

    return ModelManager(
        models=models,
        scheduling_strategy=scheduling_strategy,
    )
