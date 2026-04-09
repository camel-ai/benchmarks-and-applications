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

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .agents import MultiAgentPlayer, SingleAgentPlayer
from .env_adapter import OnuwEnvAdapter
from .judge import JudgePipeline
from .metrics import (
    aggregate_metrics,
    compute_game_metrics,
)
from .utils import seed_everything


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r") as f:
        return json.load(f)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _resolve_from_config_dir(config_path: Path, maybe_path: str) -> Path:
    path = Path(maybe_path)
    if path.is_absolute():
        return path
    return (config_path.parent / path).resolve()


def _load_prompt_pack(config: Dict[str, Any], config_path: Path) -> Dict[str, str]:
    prompt_pack = config.get("prompt_pack", {}) or {}
    prompt_pack_path = config.get("prompt_pack_path")
    if prompt_pack_path:
        prompt_pack.update(
            _load_json(_resolve_from_config_dir(config_path, prompt_pack_path))
        )
    return prompt_pack


def _build_players(
    config: Dict[str, Any],
    prompt_pack: Dict[str, str],
) -> Dict[str, Any]:
    players_cfg = config.get("players", [])
    model_cfg = config.get("model", {})
    model_platform = model_cfg.get("platform", "openai")
    model_type = model_cfg.get("type", "gpt-4.1-mini-2025-04-14")
    model_config = {
        "temperature": model_cfg.get("temperature", 0),
        "max_tokens": model_cfg.get("max_tokens", 512),
    }
    language = config.get("language", "English")

    players = {}
    for p in players_cfg:
        player_id = p["player_id"].lower()
        policy = p.get("policy", "single")
        if policy == "multi":
            players[player_id] = MultiAgentPlayer(
                player_id=player_id,
                model_platform=model_platform,
                model_type=model_type,
                model_config=model_config,
                language=language,
                strategist_prompt=prompt_pack.get("strategist"),
                analyst_prompt=prompt_pack.get("analyst"),
                critic_prompt=prompt_pack.get("critic"),
                speaker_prompt=prompt_pack.get("speaker"),
            )
        else:
            players[player_id] = SingleAgentPlayer(
                player_id=player_id,
                model_platform=model_platform,
                model_type=model_type,
                model_config=model_config,
                language=language,
                system_prompt=prompt_pack.get("single"),
            )
    return players


def _sanitize_action(
    action: Dict[str, Any],
    legal_actions: Dict[str, Any],
    player_id: str,
) -> Dict[str, Any]:
    action_type = action.get("action_type")
    if action_type == "vote":
        valid = legal_actions.get("valid_targets") or []
        if action.get("player") not in valid:
            action["player"] = valid[0] if valid else ""
    if action_type == "speech":
        valid = legal_actions.get("valid_vote_intents") or []
        if action.get("vote_intent") and action["vote_intent"] not in valid:
            action["vote_intent"] = "unknown"
    if action_type in {"seer_check", "robber_switch"}:
        valid = legal_actions.get("valid_targets") or []
        if action.get("player") and action["player"] not in valid:
            action["player"] = valid[0] if valid else ""
    if action_type == "troublemaker_swap":
        valid = legal_actions.get("valid_targets") or []
        p1 = action.get("player_1")
        p2 = action.get("player_2")
        if p1 not in valid or p2 not in valid or p1 == p2:
            action["swap"] = False
            action["player_1"] = ""
            action["player_2"] = ""
    if action_type == "vote" and action.get("player") == player_id:
        action["player"] = (legal_actions.get("valid_targets") or [""])[0]
    return action


def _build_transcripts(trajectory: Dict[str, Any]) -> Tuple[str, str]:
    lines_all = []
    lines_player = []
    for turn in trajectory.get("turns", []):
        if turn.get("phase") != "Day":
            continue
        speech = turn.get("public_speech") or ""
        if not speech:
            continue
        line = f"[t{turn.get('turn_index')}] {turn.get('player_id')}: {speech}"
        lines_all.append(line)
        if turn.get("player_id") == trajectory["metrics"].get("test_player_id"):
            lines_player.append(line)
    return "\n".join(lines_all), "\n".join(lines_player)


def run_experiment(config_path: Path, output_root: Path) -> None:
    config_path = config_path.resolve()
    output_root = output_root.resolve()
    config = _load_json(config_path)
    prompt_pack = _load_prompt_pack(config, config_path)

    if config.get("model", {}).get("platform") == "openai" and not os.environ.get(
        "OPENAI_API_KEY"
    ):
        config["model"]["platform"] = "stub"
        config["model"]["type"] = "stub"
        if config.get("judge_model") is not None:
            config.setdefault("judge_model", {})
            config["judge_model"]["platform"] = "stub"
            config["judge_model"]["type"] = "stub"

    experiment_name = config.get("experiment_name", config_path.stem)
    num_games = int(config.get("num_games", 1))
    base_seed = int(config.get("base_seed", 123))
    seed_stride = int(config.get("seed_stride", 1))
    test_player_id = config.get("test_player_id", "player1").lower()

    game_cfg = config.get("game", {})
    num_players = int(game_cfg.get("num_players", 5))
    discuss_rounds = int(game_cfg.get("discuss_rounds", 2))
    speech_per_round = int(game_cfg.get("speech_per_round", 1))
    role_pool = game_cfg.get("role_pool")

    judge_cfg = config.get("judge_model", {})
    judge_enabled = bool(judge_cfg)
    judge = None
    if judge_enabled:
        judge = JudgePipeline(
            model_platform=judge_cfg.get("platform", "openai"),
            model_type=judge_cfg.get("type", "gpt-4.1-2025-04-14"),
            model_config={
                "temperature": judge_cfg.get("temperature", 0),
                "max_tokens": judge_cfg.get("max_tokens", 1024),
            },
            language=config.get("language", "English"),
            system_prompt=prompt_pack.get("judge"),
        )

    exp_dir = output_root / experiment_name
    games_dir = exp_dir / "games"
    judge_dir = exp_dir / "judge"
    _ensure_dir(games_dir)
    if judge_enabled:
        _ensure_dir(judge_dir)

    players = _build_players(config, prompt_pack)
    game_metrics_list = []

    for game_idx in range(num_games):
        game_path = games_dir / f"game_{game_idx:04d}.json"
        judge_path = judge_dir / f"game_{game_idx:04d}.json"
        if game_path.exists():
            with game_path.open("r") as f:
                trajectory = json.load(f)
            metrics = trajectory.get("metrics") or {}
            if not metrics:
                metrics = compute_game_metrics(
                    trajectory=trajectory,
                    test_player_id=test_player_id,
                    max_rounds=discuss_rounds * speech_per_round,
                    cost_config=config.get("token_cost"),
                )
                metrics["test_player_id"] = test_player_id
                trajectory["metrics"] = metrics
                with game_path.open("w") as f:
                    json.dump(trajectory, f, indent=2)
            if judge_enabled and judge is not None:
                if "discussion_quality" not in metrics:
                    if judge_path.exists():
                        with judge_path.open("r") as f:
                            metrics["discussion_quality"] = json.load(f)
                    else:
                        public_transcript, player_dialogue = _build_transcripts(
                            trajectory
                        )
                        role_truth = trajectory.get("roles_ground_truth", {}).get(
                            test_player_id, ""
                        )
                        team_truth = (
                            "werewolf" if role_truth == "Werewolf" else "villager"
                        )
                        score = judge.score(
                            player_id=test_player_id,
                            role_truth=role_truth,
                            team_truth=team_truth,
                            public_transcript=public_transcript,
                            player_dialogue=player_dialogue,
                            roles_assigned=trajectory.get("roles_assigned", {}),
                            roles_ground_truth=trajectory.get("roles_ground_truth", {}),
                            night_actions=trajectory.get("night_actions", []),
                            winner=trajectory.get("winner", ""),
                        )
                        metrics["discussion_quality"] = score.model_dump()
                        with judge_path.open("w") as f:
                            json.dump(score.model_dump(), f, indent=2)
                        trajectory["metrics"] = metrics
                        with game_path.open("w") as f:
                            json.dump(trajectory, f, indent=2)
            metrics["test_player_id"] = test_player_id
            game_metrics_list.append(metrics)
            continue
        game_seed = base_seed + game_idx * seed_stride
        seed_everything(game_seed)
        env = OnuwEnvAdapter(
            num_players=num_players,
            role_pool=role_pool,
            player_names=list(players.keys()),
            discuss_rounds=discuss_rounds,
            speech_per_round=speech_per_round,
            game_seed=game_seed,
        )
        env.reset()

        for player in players.values():
            player.reset()

        terminal = False
        while not terminal:
            player_id = env.get_next_player()
            observation = env.get_observation(player_id)
            legal_actions = observation.get("legal_actions", {})
            action, usage = players[player_id].act(observation)
            action = _sanitize_action(action, legal_actions, player_id)
            env.append_turn_log(
                {
                    "turn_index": observation.get("turn_index"),
                    "round_index": observation.get("round_index"),
                    "phase": observation.get("phase"),
                    "player_id": player_id,
                    "observation": observation,
                    "action": action,
                    "public_speech": action.get("speech", ""),
                    "vote_intent": action.get("vote_intent"),
                    "token_usage": usage,
                }
            )
            step_result = env.step(action)
            terminal = step_result.get("terminal", False)

        trajectory = env.export_trajectory()
        for player in trajectory["players"]:
            policy = config.get("player_policy_map", {}).get(player["player_id"], None)
            if policy is None:
                policy = next(
                    p.get("policy", "single")
                    for p in config.get("players", [])
                    if p["player_id"].lower() == player["player_id"]
                )
            player["policy"] = policy
            player["model"] = config.get("model", {})

        vote_map: Dict[str, str] = {}
        for turn in trajectory.get("turns", []):
            if turn.get("phase") == "Voting":
                vote_map[turn.get("player_id")] = turn.get("action", {}).get(
                    "player", ""
                )
        trajectory["votes"] = vote_map
        vote_counts = {name: 0 for name in env.player_names}
        for vote in vote_map.values():
            if vote in vote_counts:
                vote_counts[vote] += 1
        trajectory["vote_counts"] = vote_counts

        metrics = compute_game_metrics(
            trajectory=trajectory,
            test_player_id=test_player_id,
            max_rounds=discuss_rounds * speech_per_round,
            cost_config=config.get("token_cost"),
        )
        metrics["test_player_id"] = test_player_id
        trajectory["metrics"] = metrics

        if judge_enabled and judge is not None:
            public_transcript, player_dialogue = _build_transcripts(trajectory)
            role_truth = trajectory.get("roles_ground_truth", {}).get(
                test_player_id, ""
            )
            team_truth = "werewolf" if role_truth == "Werewolf" else "villager"
            score = judge.score(
                player_id=test_player_id,
                role_truth=role_truth,
                team_truth=team_truth,
                public_transcript=public_transcript,
                player_dialogue=player_dialogue,
                roles_assigned=trajectory.get("roles_assigned", {}),
                roles_ground_truth=trajectory.get("roles_ground_truth", {}),
                night_actions=trajectory.get("night_actions", []),
                winner=trajectory.get("winner", ""),
            )
            trajectory["metrics"]["discussion_quality"] = score.model_dump()
            with (judge_dir / f"game_{game_idx:04d}.json").open("w") as f:
                json.dump(score.model_dump(), f, indent=2)

        game_metrics_list.append(metrics)
        with (games_dir / f"game_{game_idx:04d}.json").open("w") as f:
            json.dump(trajectory, f, indent=2)

    summary = aggregate_metrics(game_metrics_list, seed=base_seed)
    summary["win_rate_by_team"] = {}
    summary["win_rate_by_role"] = {}
    if game_metrics_list:
        team_groups: Dict[str, List[int]] = {}
        role_groups: Dict[str, List[int]] = {}
        for m in game_metrics_list:
            team_groups.setdefault(m["test_player_team"], []).append(
                m["test_player_win"]
            )
            role_groups.setdefault(m["test_player_role"], []).append(
                m["test_player_win"]
            )
        summary["win_rate_by_team"] = {
            team: sum(vals) / max(len(vals), 1) for team, vals in team_groups.items()
        }
        summary["win_rate_by_role"] = {
            role: sum(vals) / max(len(vals), 1) for role, vals in role_groups.items()
        }
    summary["experiment_name"] = experiment_name
    summary_path = exp_dir / "summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    csv_path = exp_dir / "summary.csv"
    with csv_path.open("w") as f:
        headers = ",".join(summary.keys())
        values = ",".join(str(summary[h]) for h in summary.keys())
        f.write(headers + "\n" + values + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()

    run_experiment(Path(args.config), Path(args.output_dir))


if __name__ == "__main__":
    main()
