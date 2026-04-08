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

import os
import random
import sys
import types
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .utils import merge_unique, seed_everything


BENCHMARK_ROOT = Path(__file__).resolve().parents[2]


def _resolve_werewolf_repo() -> Path:
    env_path = os.environ.get("WEREWOLF_REPO_PATH")
    candidates: List[Path] = []
    if env_path:
        candidates.append(Path(env_path).expanduser())

    repo_root = BENCHMARK_ROOT.parent
    candidates.extend(
        [
            BENCHMARK_ROOT / "third_party" / "Werewolf",
            repo_root / "third_party" / "Werewolf",
            repo_root / "Werewolf",
            repo_root.parent / "Werewolf",
        ]
    )

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "onuw" / "environments" / "werewolf.py").exists():
            return resolved

    searched = "\n".join(f"- {path}" for path in seen)
    raise FileNotFoundError(
        "Could not locate the Werewolf repository. Set WEREWOLF_REPO_PATH or "
        "place the upstream repo in one of these locations:\n"
        f"{searched}"
    )


def _install_agent_compat_shim() -> None:
    if "onuw.agents.agent" in sys.modules:
        return
    agent_module = types.ModuleType("onuw.agents.agent")
    # The environment only needs the sentinel constant, not the full agent stack.
    agent_module.SIGNAL_END_OF_CONVERSATION = "<<<<<<END_OF_CONVERSATION>>>>>>"
    sys.modules["onuw.agents.agent"] = agent_module


WEREWOLF_REPO = _resolve_werewolf_repo()
if str(WEREWOLF_REPO) not in sys.path:
    sys.path.insert(0, str(WEREWOLF_REPO))
_install_agent_compat_shim()

from onuw.environments.werewolf import Werewolf  # noqa: E402
from onuw.environments.base import TimeStep  # noqa: E402
from onuw.memory import Message  # noqa: E402


class SeededWerewolf(Werewolf):
    def __init__(
        self,
        *args: Any,
        night_rng: Optional[random.Random] = None,
        **kwargs: Any,
    ):
        self._night_rng = night_rng or random.Random()
        super().__init__(*args, **kwargs)

    def night_step(self, player_name: str, action: Dict) -> TimeStep:
        if self._current_phase == "Night->Seer":
            check_player = action.get("player") if action.get("player") else ""
            check_player = check_player.lower()
            if check_player == "role pool":
                message = Message(
                    agent_name=player_name,
                    content="I would like to check two roles in role pool.",
                    thought=action.get("thought", ""),
                    turn=self._current_turn,
                    visible_to=player_name,
                )
                self.message_pool.append_message(message)
                self._current_turn += 1
                roles_checked = self._night_rng.sample(self.role_pool, 2)
                self._moderator_speak(
                    f"The two roles you checked in role pool are: "
                    f"{', '.join(roles_checked)}.",
                    visible_to=player_name,
                )
            elif check_player in self.player_names:
                message = Message(
                    agent_name=player_name,
                    content=f"I would like to check {check_player}.",
                    thought=action.get("thought", ""),
                    turn=self._current_turn,
                    visible_to=player_name,
                )
                self.message_pool.append_message(message)
                self._current_turn += 1
                self._moderator_speak(
                    f"The role of {check_player} is "
                    f"{self.roles_ground_truth[check_player]}.",
                    visible_to=player_name,
                )

            if len(self._current_candidates) == 0:
                self._switch_to_robber()
            else:
                self._next_player_idx = self._current_candidates.pop(0)

            return TimeStep(
                observation=self.get_observation(self.get_next_player()),
                reward=self.get_zero_rewards(),
                terminal=self.is_terminal(),
            )

        return super().night_step(player_name=player_name, action=action)


class OnuwEnvAdapter:
    def __init__(
        self,
        num_players: int = 5,
        role_pool: Optional[List[str]] = None,
        player_names: Optional[List[str]] = None,
        discuss_rounds: int = 2,
        speech_per_round: int = 1,
        game_seed: int = 1,
        role_seed: Optional[int] = None,
        night_seed: Optional[int] = None,
    ):
        self.num_players = num_players
        self.discuss_rounds = discuss_rounds
        self.speech_per_round = speech_per_round
        self.game_seed = int(game_seed)
        self.role_seed = int(role_seed) if role_seed is not None else game_seed + 1
        self.night_seed = int(night_seed) if night_seed is not None else game_seed + 2
        seed_everything(self.game_seed)
        self._role_rng = random.Random(self.role_seed)
        self._night_rng = random.Random(self.night_seed)

        self.player_names = player_names or [
            f"player{i + 1}" for i in range(self.num_players)
        ]
        self.player_names = [name.lower() for name in self.player_names]

        self.full_role_pool = role_pool or [
            "Villager",
            "Villager",
            "Werewolf",
            "Werewolf",
            "Seer",
            "Robber",
            "Troublemaker",
            "Insomniac",
        ]
        if len(self.full_role_pool) != self.num_players + 3:
            raise ValueError(
                "role_pool must contain num_players + 3 roles, got "
                f"{len(self.full_role_pool)}"
            )

        self.roles_assigned: Dict[str, str] = {}
        self.role_pool: List[str] = []
        self._assign_roles()

        max_discuss_round = self.discuss_rounds * self.speech_per_round
        self.env = SeededWerewolf(
            player_names=self.player_names,
            roles_assigned=self.roles_assigned,
            role_pool=self.role_pool,
            max_discuss_round=max_discuss_round,
            night_rng=self._night_rng,
        )

        self.game_id = str(uuid.uuid4())
        self._step_index = 0
        self._turn_logs: List[Dict[str, Any]] = []
        self._night_actions: List[Dict[str, Any]] = []
        self._metrics: Dict[str, Any] = {}

    def _assign_roles(self) -> None:
        pool = list(self.full_role_pool)
        self._role_rng.shuffle(pool)
        self.roles_assigned = {
            self.player_names[i]: pool[i] for i in range(self.num_players)
        }
        self.role_pool = pool[self.num_players :]

    def reset(self) -> Dict[str, Any]:
        self.env.reset()
        self._step_index = 0
        self._turn_logs = []
        self._night_actions = []
        self._metrics = {}
        return self.get_observation(self.get_next_player())

    def get_next_player(self) -> Optional[str]:
        return self.env.get_next_player()

    def get_round_index(self) -> int:
        if "Day" not in self.env._current_phase:
            return 0
        return self.env._discuss_round + 1

    def _message_to_dict(self, message: Message) -> Dict[str, Any]:
        return {
            "agent_name": message.agent_name,
            "content": message.content,
            "belief": message.belief,
            "strategy": message.strategy,
            "thought": message.thought,
            "turn": message.turn,
            "timestamp": str(message.timestamp),
            "visible_to": message.visible_to,
            "msg_type": message.msg_type,
        }

    def get_observation(self, player_id: str) -> Dict[str, Any]:
        messages = self.env.get_observation(player_id, only_message=True)
        return {
            "game_id": self.game_id,
            "player_id": player_id,
            "phase": self.env._current_phase,
            "turn_index": self._step_index,
            "round_index": self.get_round_index(),
            "player_role": self.roles_assigned.get(player_id, ""),
            "visible_messages": [self._message_to_dict(m) for m in messages],
            "legal_actions": self.get_legal_actions(player_id),
            "public_state": {
                "players": list(self.player_names),
                "phase": self.env._current_phase,
            },
        }

    def get_legal_actions(self, player_id: str) -> Dict[str, Any]:
        phase = self.env._current_phase
        others = [p for p in self.player_names if p != player_id]
        if phase == "Night->Seer":
            return {
                "action_type": "seer_check",
                "valid_targets": merge_unique(others, ["role pool"]),
            }
        if phase == "Night->Robber":
            return {
                "action_type": "robber_switch",
                "valid_targets": others,
                "can_skip": True,
            }
        if phase == "Night->Troublemaker":
            return {
                "action_type": "troublemaker_swap",
                "valid_targets": others,
                "can_skip": True,
                "requires_two_distinct": True,
            }
        if phase == "Day":
            return {
                "action_type": "speech",
                "valid_vote_intents": merge_unique(others, ["unknown"]),
            }
        if phase == "Voting":
            return {"action_type": "vote", "valid_targets": others}
        return {"action_type": "noop"}

    def append_turn_log(self, record: Dict[str, Any]) -> None:
        self._turn_logs.append(record)

    def append_night_action(self, record: Dict[str, Any]) -> None:
        self._night_actions.append(record)

    def set_metrics(self, metrics: Dict[str, Any]) -> None:
        self._metrics = metrics

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        player_id = self.get_next_player()
        if player_id is None:
            raise RuntimeError("No next player available (terminal state).")

        action_type = action.get("action_type")
        native_action: Dict[str, Any] = {}
        if action_type == "seer_check":
            native_action = {
                "player": action.get("player", ""),
                "thought": action.get("thought", ""),
            }
        elif action_type == "robber_switch":
            native_action = {
                "switch": bool(action.get("switch", False)),
                "player": action.get("player", ""),
                "thought": action.get("thought", ""),
            }
        elif action_type == "troublemaker_swap":
            native_action = {
                "swap": bool(action.get("swap", False)),
                "player_1": action.get("player_1", ""),
                "player_2": action.get("player_2", ""),
                "thought": action.get("thought", ""),
            }
        elif action_type == "speech":
            native_action = {
                "speech": action.get("speech", ""),
                "belief": action.get("belief", ""),
                "strategy": action.get("strategy", ""),
                "thought": action.get("thought", ""),
            }
        elif action_type == "vote":
            native_action = {
                "player": action.get("player", ""),
                "belief": action.get("belief", ""),
                "thought": action.get("thought", ""),
            }
        else:
            native_action = action

        phase_before = self.env._current_phase
        timestep = self.env.step(player_id, native_action)

        if phase_before.startswith("Night->") and action_type in {
            "seer_check",
            "robber_switch",
            "troublemaker_swap",
        }:
            self.append_night_action(
                {
                    "phase": phase_before,
                    "player_id": player_id,
                    "action": action,
                    "roles_ground_truth_after": dict(self.env.roles_ground_truth),
                }
            )

        self._step_index += 1
        next_player = self.get_next_player()
        return {
            "terminal": timestep.terminal,
            "next_player": next_player,
            "observation": self.get_observation(next_player) if next_player else None,
            "phase": self.env._current_phase,
        }

    def export_trajectory(self) -> Dict[str, Any]:
        messages = self.env.get_observation(None, only_message=True)
        return {
            "game_id": self.game_id,
            "config": {
                "num_players": self.num_players,
                "discuss_rounds": self.discuss_rounds,
                "speech_per_round": self.speech_per_round,
                "max_discuss_round": self.discuss_rounds * self.speech_per_round,
                "role_pool_full": list(self.full_role_pool),
            },
            "seeds": {
                "game_seed": self.game_seed,
                "role_seed": self.role_seed,
                "night_seed": self.night_seed,
            },
            "players": [
                {
                    "player_id": player_id,
                    "policy": "unknown",
                    "initial_role": self.roles_assigned[player_id],
                }
                for player_id in self.player_names
            ],
            "role_pool": list(self.role_pool),
            "roles_assigned": dict(self.roles_assigned),
            "roles_ground_truth": dict(self.env.roles_ground_truth),
            "night_actions": list(self._night_actions),
            "turns": list(self._turn_logs),
            "messages": [self._message_to_dict(m) for m in messages],
            "votes": dict(self.env._players_votes),
            "vote_counts": dict(self.env._players_votes),
            "winner": self.env.winner,
            "metrics": dict(self._metrics),
        }
