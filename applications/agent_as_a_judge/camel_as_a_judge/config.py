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
"""Settings for one judge run.

This file held only the license header in the published repository, while judge.py,
the README and the benchmarking scripts all import JudgeConfig from it. The fields
are the ones that code reads; defaults follow the README, .env.example and the
defaults of JudgeAgent.check_requirement.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class JudgeConfig:
    setting: str = field(
        default_factory=lambda: os.getenv("JUDGE_SETTING", "gray_box")
    )  # "gray_box" or "black_box"
    planning: str = field(
        default_factory=lambda: os.getenv("JUDGE_PLANNING", "efficient (no planning)")
    )
    model_type: str = field(
        default_factory=lambda: os.getenv("DEFAULT_LLM", "gpt-4o-mini")
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("MODEL_TEMPERATURE", "0.0"))
    )
    majority_vote: int = 1  # number of judgments per requirement
    critical_threshold: float = 0.5  # share of "satisfied" votes needed
    include_dirs: Optional[List[str]] = None  # None means the whole workspace
    exclude_dirs: List[str] = field(
        default_factory=lambda: [
            "__pycache__",
            ".git",
            "node_modules",
            ".venv",
            "env",
            "venv",
        ]
    )
    exclude_files: List[str] = field(default_factory=lambda: [".DS_Store"])

    def __post_init__(self):
        if self.setting not in ("gray_box", "black_box"):
            raise ValueError(
                f"setting must be 'gray_box' or 'black_box', not {self.setting!r}"
            )
        if self.majority_vote < 1:
            raise ValueError("majority_vote must be at least 1")
