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

    # "pi:<provider>/<model id>" reuses a model already set up for the pi agent
    # (~/.pi/agent/models.json, or PI_MODELS_JSON): its baseUrl and apiKey.
    if model_type.startswith("pi:"):
        model_type, pi_url, pi_key = _from_pi_config(model_type[3:])
        base_url = base_url or pi_url
        api_key = api_key or pi_key or "none"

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


def _from_pi_config(name: str):
    """Map "provider/model id" to ("openai/<model id>", baseUrl, apiKey) from pi's models.json."""
    import json

    path = Path(os.getenv("PI_MODELS_JSON", Path.home() / ".pi/agent/models.json"))
    provider, _, model_id = name.partition("/")
    providers = json.loads(path.read_text()).get("providers", {})
    if provider not in providers:
        raise ValueError(
            f"pi provider {provider!r} not in {path}; have {sorted(providers)}"
        )
    p = providers[provider]
    if p.get("api") not in (None, "openai-completions"):
        raise ValueError(
            f"pi provider {provider!r} uses api {p.get('api')!r}; only openai-completions is supported"
        )
    ids = [m.get("id") for m in p.get("models", [])]
    if model_id not in ids:
        raise ValueError(
            f"model {model_id!r} not under pi provider {provider!r}; have {ids}"
        )
    return f"openai/{model_id}", p.get("baseUrl"), p.get("apiKey")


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
