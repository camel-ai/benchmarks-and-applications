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

from typing import Any

from camel.logger import get_logger

logger = get_logger(__name__)

from tau2.data_model.message import AssistantMessage, UserMessage


def _stub_warning() -> None:
    logger.error(
        "tau2.utils.llm_utils.generate is disabled in the CAMEL integration. "
        "Use camel.benchmarks.tau2_bench.adapters with ChatAgent instead of "
        "tau2's built-in LiteLLM wrappers."
    )


def generate(*args: Any, **kwargs: Any) -> UserMessage | AssistantMessage:
    """Placeholder that blocks accidental LiteLLM usage."""
    _stub_warning()
    raise RuntimeError(
        "LiteLLM has been removed from the vendored τ² benchmark. "
        "Please run through CAMEL's ChatAgent adapters."
    )
