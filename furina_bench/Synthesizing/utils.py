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
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from furina_bench.common.io import (  # noqa: E402
    extract_json_from_string,
    extract_yaml_from_string,
    read_json_to_string,
    read_yaml_to_string,
)
from furina_bench.common.llm import (  # noqa: E402
    CamelChatClient,
    ModelConfig,
    infer_provider,
)


def _build_model_config(model_name: str, temperature: float) -> ModelConfig:
    provider = infer_provider(model_name) or "openai"
    config = {
        "provider": provider,
        "model": model_name,
        "temperature": temperature,
        "max_tokens": 32768,
    }
    return ModelConfig.from_mapping(config)


@lru_cache(maxsize=16)
def _get_cached_client(model_name: str, temperature: float) -> CamelChatClient:
    return CamelChatClient(
        _build_model_config(model_name, temperature), name=model_name
    )


def get_llm_response(prompt: str, model_name: str, temperature: float = 0.0) -> str:
    response = _get_cached_client(model_name, temperature).generate_response(prompt)
    if response is None:
        raise RuntimeError(f"Model returned no response: {model_name}")
    return response


def get_llm_reasoning_response(prompt: str, model_name: str) -> str:
    response = _get_cached_client(model_name, 0.0).generate_response(prompt)
    if response is None:
        raise RuntimeError(f"Model returned no response: {model_name}")
    return response


__all__ = [
    "extract_json_from_string",
    "extract_yaml_from_string",
    "get_llm_reasoning_response",
    "get_llm_response",
    "read_json_to_string",
    "read_yaml_to_string",
]
