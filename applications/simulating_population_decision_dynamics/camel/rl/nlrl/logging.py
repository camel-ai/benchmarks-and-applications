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
"""Logging utilities for Natural-language RL runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from camel.logger import get_logger

from .types import EpisodeTrace, StepRecord

LOGGER = get_logger("rl.nlrl.logging")
DEFAULT_LOG_FILE = Path("./nlrl_logs/self_play_history.jsonl")


def _step_to_dict(step: StepRecord) -> Dict[str, Any]:
    return {
        "state_key": step.key,
        "board": "".join(step.board),
        "player": step.player,
        "chosen_move": step.chosen_move,
        "critic_evaluations": [
            {
                "move": move + 1,
                "value": step.critic_value_map.get(move),
                "lvf": step.critic_lvf_map.get(move),
            }
            for move in sorted(step.critic_value_map.keys())
        ],
    }


def log_episode(
    trace: EpisodeTrace, episode_num: int, log_file: Path = DEFAULT_LOG_FILE
) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "episode": episode_num,
        "final_reward": trace.final_reward,
        "num_steps": len(trace.steps),
        "trajectory": [_step_to_dict(step) for step in trace.steps],
    }
    try:
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        LOGGER.info("Logged episode %s to %s", episode_num, log_file)
    except Exception:  # pragma: no cover - logging should not crash training
        LOGGER.exception("Failed to log episode %s", episode_num)
