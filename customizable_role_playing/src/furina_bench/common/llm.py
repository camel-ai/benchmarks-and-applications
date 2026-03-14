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

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Lock
from typing import Any, Mapping

from dotenv import load_dotenv

from furina_bench.common.io import load_json, load_yaml
from furina_bench.common.paths import project_path, resolve_path


logger = logging.getLogger(__name__)

PROVIDER_ENV_MAP = {
    "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"),
    "gemini": ("GEMINI_API_KEY", "GEMINI_BASE_URL"),
    "google": ("GEMINI_API_KEY", "GEMINI_BASE_URL"),
    "deepseek": ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"),
    "qwen": ("QWEN_API_KEY", "QWEN_BASE_URL"),
}

THINKING_MODELS = {
    "Qwen3-235B-Thinking",
    "Qwen3-32B-Thinking",
    "Qwen3-8B-Thinking",
}


def _clean_optional(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    return value


def _merge_dict(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def infer_provider(model: str, base_url: str | None = None) -> str | None:
    model_lower = model.lower()
    url_lower = (base_url or "").lower()

    if model_lower.startswith("claude") or "anthropic" in url_lower:
        return "anthropic"
    if model_lower.startswith("gemini") or "googleapis" in url_lower:
        return "gemini"
    if model_lower.startswith("deepseek") or "deepseek" in url_lower:
        return "deepseek"
    if model_lower.startswith("qwen") or "dashscope" in url_lower:
        return "qwen"
    if model_lower.startswith(("gpt-", "o1", "o3", "o4")) or "openai" in url_lower:
        return "openai"
    return None


def normalize_model_name(
    model: str,
    provider: str | None,
    base_url: str | None = None,
) -> str:
    if "/" in model:
        return model
    if provider in {"anthropic", "gemini"}:
        prefix = "anthropic" if provider == "anthropic" else "gemini"
        return f"{prefix}/{model}"
    if provider == "deepseek" and base_url and "deepseek.com" in base_url.lower():
        return f"deepseek/{model}"
    return model


@dataclass(slots=True)
class ModelConfig:
    model: str
    api_key: str | None = None
    base_url: str | None = None
    provider: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = 16384
    top_p: float | None = None
    system_message: str | None = None
    api_key_env: str | None = None
    base_url_env: str | None = None
    extra_model_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "ModelConfig":
        raw = {key: _clean_optional(value) for key, value in mapping.items()}
        extra_model_config = dict(raw.pop("extra_model_config", {}) or {})

        model = raw["model"]
        provider = raw.get("provider") or infer_provider(model, raw.get("base_url"))

        api_key = raw.get("api_key")
        base_url = raw.get("base_url")
        api_key_env = raw.get("api_key_env")
        base_url_env = raw.get("base_url_env")

        if provider and provider in PROVIDER_ENV_MAP:
            default_api_key_env, default_base_url_env = PROVIDER_ENV_MAP[provider]
            api_key_env = api_key_env or default_api_key_env
            base_url_env = base_url_env or default_base_url_env

        if not api_key and api_key_env:
            from os import getenv

            api_key = _clean_optional(getenv(api_key_env))
        if not base_url and base_url_env:
            from os import getenv

            base_url = _clean_optional(getenv(base_url_env))

        if model in THINKING_MODELS:
            extra_model_config = _merge_dict(
                {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
                extra_model_config,
            )
            model = model.removesuffix("-Thinking")

        return cls(
            model=model,
            api_key=api_key,
            base_url=base_url,
            provider=provider,
            temperature=raw.get("temperature", 0.0),
            max_tokens=raw.get("max_tokens", 16384),
            top_p=raw.get("top_p"),
            system_message=raw.get("system_message"),
            api_key_env=api_key_env,
            base_url_env=base_url_env,
            extra_model_config=extra_model_config,
        )


def load_mapping_file(path: str) -> dict[str, Any]:
    resolved = resolve_path(path)
    if resolved.suffix.lower() in {".yaml", ".yml"}:
        return load_yaml(resolved)
    return load_json(resolved)


def load_named_model_configs(path: str) -> dict[str, ModelConfig]:
    data = load_mapping_file(path)
    models = data.get("models", data)
    return {name: ModelConfig.from_mapping(config) for name, config in models.items()}


@lru_cache(maxsize=1)
def _load_camel_runtime() -> tuple[Any, Any, Any, Any]:
    try:
        from camel.agents import ChatAgent
        from camel.messages import BaseMessage
        from camel.models import ModelFactory
        from camel.types import ModelPlatformType
    except ImportError as exc:
        raise ImportError(
            "CAMEL is required. Install dependencies with `pip install -e ./furina_bench`."
        ) from exc

    return ChatAgent, BaseMessage, ModelFactory, ModelPlatformType


class CamelChatClient:
    """Thin CAMEL wrapper used across Builder, Bench, and Synthesizing."""

    def __init__(self, config: ModelConfig, name: str = "assistant"):
        load_dotenv(project_path(".env"))
        load_dotenv()

        ChatAgent, BaseMessage, ModelFactory, ModelPlatformType = _load_camel_runtime()
        self._chat_agent_cls = ChatAgent
        self._message_cls = BaseMessage
        self._lock = Lock()
        self.config = config
        self.name = name

        model_config_dict: dict[str, Any] = {
            "temperature": config.temperature,
        }
        if config.max_tokens is not None:
            model_config_dict["max_tokens"] = config.max_tokens
        if config.top_p is not None:
            model_config_dict["top_p"] = config.top_p
        if config.api_key:
            model_config_dict["api_key"] = config.api_key
        if config.base_url:
            model_config_dict["api_base"] = config.base_url
        model_config_dict = _merge_dict(model_config_dict, config.extra_model_config)

        resolved_model_name = normalize_model_name(
            config.model,
            config.provider,
            config.base_url,
        )
        self.model = ModelFactory.create(
            model_platform=ModelPlatformType.LITELLM,
            model_type=resolved_model_name,
            model_config_dict=model_config_dict,
        )

    def _build_agent(self, system_message: str | None = None):
        system_prompt = (
            system_message or self.config.system_message or f"You are {self.name}."
        )
        sys_msg = self._message_cls.make_assistant_message(
            role_name=self.name,
            content=system_prompt,
        )
        return self._chat_agent_cls(system_message=sys_msg, model=self.model)

    @staticmethod
    def _strip_reasoning(content: str) -> str:
        text = content.strip()
        if "<think>" in text and "</think>" in text:
            text = text.rsplit("</think>", maxsplit=1)[-1].strip() or text
        return text

    def generate_response(
        self, prompt: str, system_message: str | None = None
    ) -> str | None:
        with self._lock:
            agent = self._build_agent(system_message)
            user_msg = self._message_cls.make_user_message(
                role_name="User",
                content=prompt,
            )
            response = agent.step(user_msg)
            if not getattr(response, "msgs", None):
                logger.warning("CAMEL returned no messages for %s", self.name)
                return None
            content = response.msgs[0].content or ""
            return self._strip_reasoning(content)

    def generate_response_with_thinking_count(
        self,
        prompt: str,
        system_message: str | None = None,
    ) -> tuple[str | None, int]:
        return self.generate_response(prompt, system_message=system_message), 0
