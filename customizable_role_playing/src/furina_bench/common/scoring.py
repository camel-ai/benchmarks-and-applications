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

from copy import deepcopy
from typing import Any


FORWARD_POINTS = {1: 3.0, 2: 1.0, 3: 0.5, 4: 0.0, 5: 0.0}
REVERSE_POINTS = {1: 0.0, 2: 0.0, 3: 0.5, 4: 1.0, 5: 3.0}
SCORE_DISTRIBUTION_TEMPLATE = {str(index): 0 for index in range(1, 6)}


def score_to_points(score: int, test_model_first: bool) -> float:
    mapping = FORWARD_POINTS if test_model_first else REVERSE_POINTS
    return mapping.get(score, 0.5)


def score_to_arena_points(score: int) -> float:
    return FORWARD_POINTS.get(score, 0.5)


def new_dimension_result() -> dict[str, Any]:
    return {
        "model1_wins": 0,
        "model2_wins": 0,
        "ties": 0,
        "model1_score_sum": 0.0,
        "total_evaluations": 0,
        "score_distribution": deepcopy(SCORE_DISTRIBUTION_TEMPLATE),
    }


def create_dimension_result_map(dimensions: list[str]) -> dict[str, dict[str, Any]]:
    return {dimension: new_dimension_result() for dimension in dimensions}


def update_dimension_result(
    result_map: dict[str, dict[str, Any]],
    dimension: str,
    choice: str,
    score: int,
) -> None:
    if dimension not in result_map:
        return

    stats = result_map[dimension]
    if choice == "model1":
        stats["model1_wins"] += 1
    elif choice == "model2":
        stats["model2_wins"] += 1
    else:
        stats["ties"] += 1

    stats["model1_score_sum"] += score_to_arena_points(score)
    stats["total_evaluations"] += 1
    stats["score_distribution"][str(score)] += 1


def finalize_dimension_results(
    result_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    for stats in result_map.values():
        total = stats["model1_wins"] + stats["model2_wins"] + stats["ties"]
        stats["model1_win_rate"] = stats["model1_wins"] / total if total else 0.0
        stats["model1_tie_rate"] = stats["ties"] / total if total else 0.0
        stats["model1_lose_rate"] = stats["model2_wins"] / total if total else 0.0
        stats["arena_hard_score"] = (
            stats["model1_score_sum"] / stats["total_evaluations"]
            if stats["total_evaluations"]
            else 0.5
        )
    return result_map


def average(values: list[float], default: float = 0.0) -> float:
    return sum(values) / len(values) if values else default
