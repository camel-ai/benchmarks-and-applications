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

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class MeanFieldStep:
    """Trajectory entry for a single agent generation inside the mean-field simulation."""

    step: int
    agent_index: int
    topic: str
    state: str
    generated_comment: str
    real_comment: str
    log_prob: float
    mf_loss: float
    mean_field: str
    hot_count: int
    output_probability: Optional[float] = None
    real_comment_log_prob: Optional[float] = None
    real_comment_probability: Optional[float] = None
    fans_count: Optional[int] = None
    real_comment_average_log_probability: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "agent_index": self.agent_index,
            "topic": self.topic,
            "state": self.state,
            "generated_comment": self.generated_comment,
            "real_comment": self.real_comment,
            "log_prob": self.log_prob,
            "mf_loss": self.mf_loss,
            "mean_field": self.mean_field,
            "hot_count": self.hot_count,
            "output_probability": self.output_probability,
            "real_comment_log_prob": self.real_comment_log_prob,
            "real_comment_probability": self.real_comment_probability,
            "real_comment_average_log_probability": self.real_comment_average_log_probability,
            **self.extra,
        }
