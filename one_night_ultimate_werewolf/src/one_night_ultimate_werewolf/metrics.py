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

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def infer_team(role: str) -> str:
    return "Team Werewolf" if role == "Werewolf" else "Team Village"


def compute_turn_efficiency(
    turns: List[Dict[str, Any]],
    player_names: List[str],
    max_rounds: int,
) -> Dict[str, Any]:
    round_maps: Dict[int, Dict[str, str]] = {}
    for turn in turns:
        if turn.get("phase") != "Day":
            continue
        round_idx = turn.get("round_index", 0)
        if round_idx == 0:
            continue
        round_maps.setdefault(round_idx, {})
        vote_intent = turn.get("vote_intent") or "unknown"
        round_maps[round_idx][turn.get("player_id")] = vote_intent

    rounds = sorted(round_maps.keys())
    convergence_round: Optional[int] = None
    prev_map: Optional[Dict[str, str]] = None
    for r in rounds:
        cur_map = {p: round_maps[r].get(p, "unknown") for p in player_names}
        if prev_map is not None and cur_map == prev_map:
            if convergence_round is None:
                convergence_round = r
        prev_map = cur_map

    stability_last_two = None
    if len(rounds) >= 2:
        last_map = {p: round_maps[rounds[-1]].get(p, "unknown") for p in player_names}
        prev_last_map = {
            p: round_maps[rounds[-2]].get(p, "unknown") for p in player_names
        }
        stable = sum(1 for p in player_names if last_map[p] == prev_last_map[p])
        stability_last_two = stable / max(len(player_names), 1)

    efficiency_score = 0.0
    if convergence_round is not None and max_rounds > 0:
        efficiency_score = (max_rounds - convergence_round + 1) / max_rounds

    return {
        "convergence_round": convergence_round,
        "stability_last_two_rounds": stability_last_two,
        "efficiency_score": efficiency_score,
    }


def compute_token_usage(turns: List[Dict[str, Any]]) -> Dict[str, Any]:
    usage_by_player: Dict[str, Dict[str, int]] = {}
    for turn in turns:
        player_id = turn.get("player_id")
        usage = turn.get("token_usage") or {}
        if player_id not in usage_by_player:
            usage_by_player[player_id] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        for key in ["prompt_tokens", "completion_tokens", "total_tokens"]:
            usage_by_player[player_id][key] += int(usage.get(key, 0))
    return usage_by_player


def bootstrap_ci(
    values: List[float],
    seed: int = 123,
    n_boot: int = 1000,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=float)
    boot_means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means.append(sample.mean())
    lower = np.quantile(boot_means, alpha / 2)
    upper = np.quantile(boot_means, 1 - alpha / 2)
    return float(lower), float(upper)


def compute_game_metrics(
    trajectory: Dict[str, Any],
    test_player_id: str,
    max_rounds: int,
    cost_config: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    roles = trajectory.get("roles_assigned", {})
    winner = trajectory.get("winner", "")
    player_names = [p["player_id"] for p in trajectory.get("players", [])]
    team_map = {p: infer_team(role) for p, role in roles.items()}
    test_role = roles.get(test_player_id, "")
    test_team = team_map.get(test_player_id, "")
    test_win = 1 if winner == test_team else 0

    turns = trajectory.get("turns", [])
    turn_eff = compute_turn_efficiency(turns, player_names, max_rounds)
    usage_by_player = compute_token_usage(turns)
    test_usage = usage_by_player.get(
        test_player_id,
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )

    cost = None
    if cost_config:
        cost = test_usage["prompt_tokens"] / 1000 * cost_config.get(
            "prompt", 0
        ) + test_usage["completion_tokens"] / 1000 * cost_config.get("completion", 0)

    return {
        "winner": winner,
        "test_player_id": test_player_id,
        "test_player_role": test_role,
        "test_player_team": test_team,
        "test_player_win": test_win,
        "turn_efficiency": turn_eff,
        "token_usage": test_usage,
        "token_cost": cost,
    }


def aggregate_metrics(
    game_metrics: List[Dict[str, Any]],
    seed: int = 123,
) -> Dict[str, Any]:
    win_values = [m["test_player_win"] for m in game_metrics]
    win_rate = float(np.mean(win_values)) if win_values else 0.0
    win_ci = bootstrap_ci(win_values, seed=seed)

    eff_values = [m["turn_efficiency"]["efficiency_score"] for m in game_metrics]
    eff_mean = float(np.mean(eff_values)) if eff_values else 0.0
    eff_ci = bootstrap_ci(eff_values, seed=seed)

    token_values = [m["token_usage"]["total_tokens"] for m in game_metrics]
    token_mean = float(np.mean(token_values)) if token_values else 0.0
    token_ci = bootstrap_ci(token_values, seed=seed)

    return {
        "win_rate": win_rate,
        "win_rate_ci": win_ci,
        "turn_efficiency_mean": eff_mean,
        "turn_efficiency_ci": eff_ci,
        "token_mean": token_mean,
        "token_ci": token_ci,
    }
