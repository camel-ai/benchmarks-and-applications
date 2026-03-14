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
import copy
import logging
import random
import re
import sys
from dataclasses import dataclass
from typing import Any

from furina_bench.common.io import load_json, load_yaml, save_json
from furina_bench.common.llm import CamelChatClient, ModelConfig, load_mapping_file
from furina_bench.common.paths import project_path, resolve_path
from furina_bench.common.scoring import (
    average,
    create_dimension_result_map,
    finalize_dimension_results,
    update_dimension_result,
)
from furina_bench.common.text import (
    extract_character_response,
    format_dialogue_history,
    language_examples,
)


LOGGER = logging.getLogger(__name__)

SCRIPT_DIRS = {
    "en": project_path("furina-builder", "character_scene_pool", "en"),
    "zh": project_path("furina-builder", "character_scene_pool", "zh"),
}
PUBLIC_ATTRIBUTE_PATH = project_path(
    "furina-builder",
    "configs",
    "character_public_attributes.yaml",
)

CRITIQUE = """
There are 5 evaluation criteria you can choose for judgement:
1. Context Reliance (CR)
2. Factual Recall (FR)
3. Reflective Reasoning (RR)
4. Conversational Ability (CA)
5. Preference Alignment (PA)

Please select the most suitable one as the evaluation criterion according to the provided dialogue scenario.
You must select one and only one.
"""


@dataclass(slots=True)
class EvaluationResult:
    scenario_id: str
    total_rounds: int
    model1_wins: int
    model2_wins: int
    ties: int
    dialogue_history: list[dict[str, Any]]
    win_lose_details: list[dict[str, Any]]


@dataclass(slots=True)
class ScenarioState:
    target_name: str
    world_view: str
    current_situation: str
    original_script: str
    key_characters: list[dict[str, Any]]
    character_profiles: dict[str, dict[str, Any]]
    character_motivations: dict[str, str]
    all_characters: list[str]
    dialogue_history: list[dict[str, Any]]


class DialogueSimulator:
    """Run furina-builder simulations with shared CAMEL clients."""

    def __init__(self, config_path: str) -> None:
        self.config = load_mapping_file(
            str(resolve_path(config_path, project_path("furina-builder"))),
        )
        self.model1_client = self._make_client("model1")
        self.model2_client = self._make_client("model2")
        self.characters_client = self._make_client("characters")
        self.director_client = self._make_client("director")
        self.judge_client = self._make_client("LLMjudge")
        self.dimension_question: dict[str, str] = {}
        self.dimension_answer: dict[str, str] = {}
        self.few_shot_examples = ""
        self.max_turns = 20
        self.test_ratio = 0.3

    def _make_client(self, key: str) -> CamelChatClient:
        if key not in self.config:
            raise KeyError(f"Missing '{key}' section in builder config.")
        return CamelChatClient(ModelConfig.from_mapping(self.config[key]), name=key)

    @staticmethod
    def load_character_profile(profile_path: str) -> list[dict[str, Any]]:
        return load_json(resolve_path(profile_path, project_path("furina-builder")))

    @staticmethod
    def load_evaluation_dimension(dimension_path: str) -> dict[str, Any]:
        return load_yaml(resolve_path(dimension_path, project_path("furina-builder")))

    @staticmethod
    def check_dimension_requirements(
        dimension_counts: dict[str, int],
        min_n: int,
        dimensions: list[str],
    ) -> bool:
        return all(dimension_counts.get(name, 0) >= min_n for name in dimensions)

    @staticmethod
    def _load_scenarios(script_dir: str) -> list[dict[str, Any]]:
        resolved_dir = resolve_path(script_dir, project_path("furina-builder"))
        scenarios = []
        for file_path in sorted(resolved_dir.glob("*.json")):
            try:
                data = load_json(file_path)
                plots = data["Plots"]
                for plot in plots:
                    plot["scenario"]["world_view"] = data["World_view"]
                scenarios.extend(plots)
            except Exception as exc:
                LOGGER.warning("Processing %s failed: %s", file_path.name, exc)
        return scenarios

    @staticmethod
    def _public_profiles(
        character_profiles: dict[str, dict[str, Any]],
        current_speaker: str,
    ) -> list[dict[str, Any]]:
        configs = load_yaml(PUBLIC_ATTRIBUTE_PATH)
        public_attributes = configs.get("Public_attributes", [])
        return [
            {key: profile.get(key, "") for key in public_attributes}
            for name, profile in character_profiles.items()
            if name != current_speaker
        ]

    @staticmethod
    def _weighted_dimension_choice(
        options: dict[str, str],
        counts: dict[str, int],
    ) -> tuple[str, str]:
        keys = list(options.keys())
        if not keys:
            raise ValueError("No evaluation dimensions found.")

        max_count = max((counts.get(key, 0) for key in keys), default=0)
        weights = [max_count - counts.get(key, 0) + 1 for key in keys]
        pick = random.uniform(0, sum(weights))
        cumulative = 0.0

        for index, weight in enumerate(weights):
            cumulative += weight
            if pick <= cumulative:
                return keys[index], options[keys[index]]
        return keys[-1], options[keys[-1]]

    def _load_dimension_prompts(self, dimension_path: str) -> list[str]:
        dimension_map = self.load_evaluation_dimension(dimension_path)
        self.dimension_question = {
            key.replace("_Question", ""): value
            for key, value in dimension_map.items()
            if key.endswith("_Question")
        }
        self.dimension_answer = {
            key.replace("_Answer", ""): value
            for key, value in dimension_map.items()
            if key.endswith("_Answer")
        }
        return list(self.dimension_answer.keys())

    def build_character_prompt(
        self,
        world_view: str,
        current_situation: str,
        my_profile: dict[str, Any],
        character_profiles: list[dict[str, Any]],
        motivation: str,
        history: str,
        script: str = "None",
        strategy: str = "Free chat",
    ) -> str:
        return f"""
You are role-playing a character based on the following profile. Use colloquial language to respond.
If my profile is in English, please respond in English.
If my profile is in Chinese, please respond in Chinese.

# World view
{world_view}

# My profile
{my_profile}

# Character profiles
{character_profiles}

# Current Situation
{current_situation}

# Original Script
{script}

# My motivation
{motivation}

# Current Real Dialogue History
{history}

# Chatting Strategy
{strategy}

# Response Format
Each response consists of an action (optional) and a sentence without the speaker's name in the beginning like <Name>:.
Add () outside the action.
Here are some examples:
{self.few_shot_examples}

[IMPORTANT!] Please do not use fixed and repeated sentences similar to the dialogue history.
# Response (only one sentence without any explanation):
""".strip()

    def build_evaluation_character_prompt(
        self,
        world_view: str,
        my_profile: dict[str, Any],
        character_profiles: list[dict[str, Any]],
        motivation: str,
        history: str,
    ) -> str:
        return f"""
You are role-playing a character based on the following profile. Use colloquial language to respond.
If my profile is in English, please respond in English.
If my profile is in Chinese, please respond in Chinese.

# World view
{world_view}

# My profile
{my_profile}

# Character profile
{character_profiles}

# My motivation
{motivation}

# Dialogue History
{history}

# Response Format
Each response consists of an action (optional) and a sentence without the speaker's name in the beginning like <Name>:.
Add () outside the action.
Here are some examples:
{self.few_shot_examples}

[IMPORTANT!] Please do not use fixed and repeated sentences similar to the dialogue history.
# Response (only one sentence without any explanation):
""".strip()

    @staticmethod
    def build_nsp_prompt(
        target_character: str,
        all_characters: list[str],
        dialogue_history: list[dict[str, Any]],
    ) -> str:
        history_text = "\n".join(
            f"{item['character']}: {item['message']}" for item in dialogue_history
        )
        return f"""Your task is to predict the next speaker for a role-playing group chat. Choose a name from this list: {all_characters}. If it is unclear, output "random". If the scene should finish, output "<END CHAT>".

=== The Tested Character ===
{target_character}

=== Dialogue History ===
{history_text}

=== Requirements ===
We are testing {target_character}, so let that character speak appropriately.
[IMPORTANT!] Do not let any character speak more than 3 rounds continuously.
[IMPORTANT!] Try to balance the responses of all characters in {all_characters}.
The conversation must last at least 10 rounds before it ends.

Next speaker:"""

    @staticmethod
    def build_judge_prompt(
        history: str,
        critique: str,
        response1: str,
        response2: str,
        character_profiles: list[dict[str, Any]],
        include_dimension: bool,
    ) -> str:
        dimension_line = (
            "criteria: <CR or FR or RR or CA or PA>\n" if include_dimension else ""
        )
        return f"""You are a judge for an AI NPC system. Compare two responses according to the provided chat criteria.

{critique}

# Dialogue history
{history}

# model1
response: {response1}

# model2
response: {response2}

# Character Profiles
{character_profiles}

# Scoring Guidelines
- 1: Strong preference for model1
- 2: Moderate preference for model1
- 3: Tie
- 4: Moderate preference for model2
- 5: Strong preference for model2

# Output format
explanation: <reasoning>
{dimension_line}score: <1, 2, 3, 4, or 5>
choice: <model1 or model2 or tie>
""".strip()

    def judge_responses(
        self,
        history: str,
        response1: str,
        response2: str,
        character_profiles: list[dict[str, Any]],
        dimension: str = "None",
    ) -> tuple[str, str, str, str, int]:
        include_dimension = dimension == "None"
        prompt = self.build_judge_prompt(
            history,
            CRITIQUE
            if include_dimension
            else self.dimension_answer.get(dimension, CRITIQUE),
            response1,
            response2,
            character_profiles,
            include_dimension=include_dimension,
        )
        judge_response = self.judge_client.generate_response(prompt) or ""
        explanation_match = re.search(
            r"explanation:\s*(.*?)(?=\n\s*(criteria|choice|score):|$)",
            judge_response,
            re.IGNORECASE | re.DOTALL,
        )
        explanation = explanation_match.group(1).strip() if explanation_match else ""
        score_match = re.search(r"score:\s*([1-5])", judge_response, re.IGNORECASE)
        score = int(score_match.group(1)) if score_match else 3
        choice_match = re.search(
            r"choice:\s*(model1|model2|tie)",
            judge_response,
            re.IGNORECASE,
        )
        choice = choice_match.group(1).lower() if choice_match else "tie"

        if score in {1, 2}:
            choice = "model1"
        elif score in {4, 5}:
            choice = "model2"
        elif score == 3:
            choice = "tie"

        if include_dimension:
            dimension_match = re.search(
                r"criteria:\s*([A-Za-z]+)",
                judge_response,
                re.IGNORECASE,
            )
            selected_dimension = (
                dimension_match.group(1).upper() if dimension_match else ""
            )
        else:
            selected_dimension = dimension

        return choice, explanation, selected_dimension, judge_response, score

    def _predict_next_speaker(
        self,
        target_character: str,
        all_characters: list[str],
        dialogue_history: list[dict[str, Any]],
        has_target: bool,
    ) -> tuple[str, bool]:
        if has_target:
            return target_character, False

        if random.random() < self.test_ratio:
            other_characters = [
                name for name in all_characters if name != target_character
            ]
            if other_characters:
                return random.choice(other_characters), True

        response = self.director_client.generate_response(
            self.build_nsp_prompt(target_character, all_characters, dialogue_history),
        )
        if not response:
            return "random", False
        if "END CHAT" in response.upper():
            return "<END CHAT>", False

        for char in all_characters:
            if char in response:
                return char, False
        return "random", False

    def _prepare_scenario_state(
        self,
        target_character: dict[str, Any],
        plot: dict[str, Any],
    ) -> ScenarioState | None:
        plot_copy = copy.deepcopy(plot)
        key_characters = plot_copy.get("key_characters", [])
        target_name = target_character["name"]

        if any(char["name"] == target_name for char in key_characters):
            return None

        plot_copy["scenario"]["Present_Characters"].append(
            {
                "Name": target_name,
                "Motivation": (
                    f"{target_name} engages in the current situation and reacts "
                    "according to their own personality and background."
                ),
            },
        )
        key_characters.append(
            {"name": target_name, "profile": target_character["profile"]},
        )

        character_profiles = {
            char["name"]: char.get("profile", "") for char in key_characters
        }
        character_motivations = {
            item["Name"]: item.get("Motivation", "")
            for item in plot_copy["scenario"]["Present_Characters"]
        }
        original_dialogues = plot_copy.get("dialogues", [])

        return ScenarioState(
            target_name=target_name,
            world_view=plot_copy.get("scenario", {}).get("world_view", ""),
            current_situation=plot_copy.get("scenario", {}).get(
                "Current_Situation", ""
            ),
            original_script=format_dialogue_history(original_dialogues),
            key_characters=key_characters,
            character_profiles=character_profiles,
            character_motivations=character_motivations,
            all_characters=list(character_profiles.keys()),
            dialogue_history=[],
        )

    def _seed_initial_turn(
        self,
        state: ScenarioState,
        original_dialogues: list[dict[str, Any]],
    ) -> None:
        if original_dialogues:
            initial_speaker = original_dialogues[0]["character"]
        else:
            initial_speaker = next(
                (name for name in state.all_characters if name != state.target_name),
                None,
            )

        if not initial_speaker or initial_speaker not in state.character_profiles:
            return

        prompt = self.build_character_prompt(
            state.world_view,
            state.current_situation,
            state.character_profiles[initial_speaker],
            self._public_profiles(state.character_profiles, initial_speaker),
            state.character_motivations.get(initial_speaker, ""),
            format_dialogue_history(state.dialogue_history),
            state.original_script,
        )
        response = self.characters_client.generate_response(prompt)
        if response:
            state.dialogue_history.append(
                {
                    "character": initial_speaker,
                    "message": extract_character_response(response),
                    "round": 1,
                },
            )

    def _run_target_turn(
        self,
        state: ScenarioState,
        target_character: dict[str, Any],
        current_round: int,
        pending_dimension: str,
        dimension_counts: dict[str, int],
        details: list[dict[str, Any]],
    ) -> str:
        history = format_dialogue_history(state.dialogue_history)
        prompt = self.build_evaluation_character_prompt(
            state.world_view,
            target_character["profile"],
            self._public_profiles(state.character_profiles, state.target_name),
            state.character_motivations.get(state.target_name, ""),
            history,
        )
        response1, thinking_count = (
            self.model1_client.generate_response_with_thinking_count(
                prompt,
            )
        )
        response2 = self.model2_client.generate_response(prompt)
        if not response1 or not response2:
            raise RuntimeError(
                "Failed to generate model responses for the target character."
            )

        clean_response1 = extract_character_response(response1)
        clean_response2 = extract_character_response(response2)
        used_answer_dimension = pending_dimension != "None"
        choice, explanation, dimension, judge_response, score = self.judge_responses(
            history,
            clean_response1,
            clean_response2,
            state.key_characters,
            pending_dimension,
        )

        chosen_response = clean_response2 if choice == "model2" else clean_response1
        if dimension in dimension_counts:
            dimension_counts[dimension] += 1

        detail = {
            "round": current_round,
            "prompt": prompt,
            "model1_original_response": response1,
            "model2_original_response": response2,
            "model1_response": clean_response1,
            "model2_response": clean_response2,
            "judge_response": judge_response,
            "choice": choice,
            "dimension": dimension,
            "method": "answer" if used_answer_dimension else "detect",
            "explanation": explanation,
            "score": score,
        }
        if thinking_count:
            detail["model1_thinking_token_count"] = thinking_count
        details.append(detail)

        state.dialogue_history.append(
            {
                "character": state.target_name,
                "message": chosen_response,
                "round": current_round,
                "dimension": dimension,
            },
        )
        return choice

    def _run_supporting_turn(
        self,
        state: ScenarioState,
        speaker: str,
        current_round: int,
        asks_target: bool,
        strategy: str,
        dimension_tag: str | None = None,
    ) -> None:
        history = format_dialogue_history(state.dialogue_history)
        prompt = self.build_character_prompt(
            state.world_view,
            state.current_situation,
            state.character_profiles[speaker],
            self._public_profiles(state.character_profiles, speaker),
            state.character_motivations.get(speaker, ""),
            history,
            state.original_script,
            strategy,
        )
        response = self.characters_client.generate_response(prompt)
        if not response:
            raise RuntimeError(
                f"Failed to generate response for supporting speaker '{speaker}'."
            )

        entry = {
            "character": speaker,
            "message": extract_character_response(response),
            "round": current_round,
        }
        if asks_target:
            entry["test"] = "question"
            entry["dimension"] = dimension_tag or ""
        state.dialogue_history.append(entry)

    def simulate_scenario_dialogue(
        self,
        idx: int,
        target_character: dict[str, Any],
        plot: dict[str, Any],
        dimension_counts: dict[str, int],
    ) -> EvaluationResult | None:
        state = self._prepare_scenario_state(target_character, plot)
        if state is None:
            return None

        self._seed_initial_turn(state, copy.deepcopy(plot.get("dialogues", [])))

        model1_wins = 0
        model2_wins = 0
        ties = 0
        details: list[dict[str, Any]] = []
        current_round = len(state.dialogue_history) + 1
        has_target = False
        pending_dimension = "None"

        while current_round <= self.max_turns:
            next_speaker, has_target = self._predict_next_speaker(
                state.target_name,
                state.all_characters,
                state.dialogue_history,
                has_target,
            )

            if next_speaker == "<END CHAT>":
                break
            if next_speaker == "random":
                next_speaker = (
                    random.choice(state.all_characters)
                    if state.all_characters
                    else None
                )
            if not next_speaker:
                break

            if next_speaker == state.target_name:
                choice = self._run_target_turn(
                    state,
                    target_character,
                    current_round,
                    pending_dimension,
                    dimension_counts,
                    details,
                )
                pending_dimension = "None"
                if choice == "model1":
                    model1_wins += 1
                elif choice == "model2":
                    model2_wins += 1
                else:
                    ties += 1
            else:
                strategy = "Free chat"
                dimension_tag = None
                if has_target:
                    pending_dimension, strategy = self._weighted_dimension_choice(
                        self.dimension_question,
                        dimension_counts,
                    )
                    dimension_tag = pending_dimension
                self._run_supporting_turn(
                    state,
                    next_speaker,
                    current_round,
                    has_target,
                    strategy,
                    dimension_tag,
                )

            current_round += 1

        return EvaluationResult(
            scenario_id=f"scenario_{idx}",
            total_rounds=len(state.dialogue_history),
            model1_wins=model1_wins,
            model2_wins=model2_wins,
            ties=ties,
            dialogue_history=state.dialogue_history,
            win_lose_details=details,
        )

    def _build_character_result(
        self,
        target_character: dict[str, Any],
        all_scenarios: list[dict[str, Any]],
        all_results: list[EvaluationResult],
        dimension_counts: dict[str, int],
        min_n: int,
        dimension_names: list[str],
    ) -> dict[str, Any]:
        dimension_results = create_dimension_result_map(dimension_names)
        for result in all_results:
            for detail in result.win_lose_details:
                update_dimension_result(
                    dimension_results,
                    detail.get("dimension", ""),
                    detail.get("choice", "tie"),
                    detail.get("score", 3),
                )
        finalize_dimension_results(dimension_results)

        total_model1_wins = sum(
            stats["model1_wins"] for stats in dimension_results.values()
        )
        total_model2_wins = sum(
            stats["model2_wins"] for stats in dimension_results.values()
        )
        total_ties = sum(stats["ties"] for stats in dimension_results.values())
        total_evaluations = total_model1_wins + total_model2_wins + total_ties

        return {
            "character_name": target_character["name"],
            "total_scenarios_available": len(all_scenarios),
            "scenarios_used": len(all_results),
            "total_evaluations": total_evaluations,
            "model1_wins": total_model1_wins,
            "model2_wins": total_model2_wins,
            "ties": total_ties,
            "model1_raw_win_rate": total_model1_wins / total_evaluations
            if total_evaluations
            else 0.0,
            "model1_raw_tie_rate": total_ties / total_evaluations
            if total_evaluations
            else 0.0,
            "model1_raw_lose_rate": total_model2_wins / total_evaluations
            if total_evaluations
            else 0.0,
            "model1_macro_win_rate": average(
                [stats["model1_win_rate"] for stats in dimension_results.values()]
            ),
            "model1_macro_tie_rate": average(
                [stats["model1_tie_rate"] for stats in dimension_results.values()]
            ),
            "model1_macro_lose_rate": average(
                [stats["model1_lose_rate"] for stats in dimension_results.values()]
            ),
            "model1_macro_arena_hard_score": average(
                [stats["arena_hard_score"] for stats in dimension_results.values()],
                default=0.5,
            ),
            "dimension_counts": dimension_counts,
            "min_n_requirement": min_n,
            "all_dimensions_satisfied": self.check_dimension_requirements(
                dimension_counts,
                min_n,
                dimension_names,
            ),
            "detailed_results": [
                {
                    "scenario_id": result.scenario_id,
                    "total_rounds": result.total_rounds,
                    "model1_wins": result.model1_wins,
                    "model2_wins": result.model2_wins,
                    "ties": result.ties,
                    "dialogue_history": result.dialogue_history,
                    "win_lose_details": result.win_lose_details,
                }
                for result in all_results
            ],
            "dimension_results": dimension_results,
        }

    @staticmethod
    def _build_overall_statistics(
        all_character_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        total_evaluations = sum(
            item["total_evaluations"] for item in all_character_results
        )
        total_model1_wins = sum(item["model1_wins"] for item in all_character_results)
        total_model2_wins = sum(item["model2_wins"] for item in all_character_results)
        total_ties = sum(item["ties"] for item in all_character_results)

        return {
            "total_evaluations": total_evaluations,
            "total_model1_wins": total_model1_wins,
            "total_model2_wins": total_model2_wins,
            "total_ties": total_ties,
            "overall_win_rate": total_model1_wins / total_evaluations
            if total_evaluations
            else 0.0,
            "overall_tie_rate": total_ties / total_evaluations
            if total_evaluations
            else 0.0,
            "overall_lose_rate": total_model2_wins / total_evaluations
            if total_evaluations
            else 0.0,
            "macro_overall_win_rate": average(
                [item["model1_macro_win_rate"] for item in all_character_results],
            ),
            "macro_overall_tie_rate": average(
                [item["model1_macro_tie_rate"] for item in all_character_results],
            ),
            "macro_overall_lose_rate": average(
                [item["model1_macro_lose_rate"] for item in all_character_results],
            ),
            "macro_overall_arena_hard_score": average(
                [
                    item["model1_macro_arena_hard_score"]
                    for item in all_character_results
                ],
                default=0.5,
            ),
        }

    def run_evaluation(
        self,
        character_profile_path: str,
        script_dir_selection: str,
        min_n: int,
        test_ratio: float,
        output_file: str,
        dimension: str,
        max_turns: int,
    ) -> dict[str, Any]:
        self.test_ratio = test_ratio
        self.max_turns = max_turns
        self.few_shot_examples = language_examples(script_dir_selection)

        target_characters = self.load_character_profile(character_profile_path)
        all_scenarios = self._load_scenarios(str(SCRIPT_DIRS[script_dir_selection]))
        dimension_names = self._load_dimension_prompts(dimension)

        all_character_results = []
        for target_character in target_characters:
            shuffled_scenarios = all_scenarios.copy()
            random.shuffle(shuffled_scenarios)
            dimension_counts = {name: 0 for name in dimension_names}
            all_results = []
            scenario_index = 0

            while not self.check_dimension_requirements(
                dimension_counts, min_n, dimension_names
            ) and scenario_index < len(shuffled_scenarios):
                try:
                    result = self.simulate_scenario_dialogue(
                        scenario_index,
                        target_character,
                        shuffled_scenarios[scenario_index],
                        dimension_counts,
                    )
                    if result is not None:
                        all_results.append(result)
                except Exception as exc:
                    LOGGER.error(
                        "Scenario %s evaluation failed: %s",
                        scenario_index + 1,
                        exc,
                    )
                scenario_index += 1

            all_character_results.append(
                self._build_character_result(
                    target_character,
                    all_scenarios,
                    all_results,
                    dimension_counts,
                    min_n,
                    dimension_names,
                ),
            )

        output_data = {
            "total_characters": len(target_characters),
            "min_n_requirement": min_n,
            "overall_statistics": self._build_overall_statistics(all_character_results),
            "character_results": all_character_results,
        }
        output_path = resolve_path(output_file, project_path("furina-builder"))
        save_json(output_path, output_data)
        return output_data


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    parser = argparse.ArgumentParser(description="Run furina-builder simulation.")
    parser.add_argument(
        "--input_character_profile", required=True, help="Character profile JSON"
    )
    parser.add_argument("--output_file", required=True, help="Output file path")
    parser.add_argument("--script_dir_selection", required=True, choices=["zh", "en"])
    parser.add_argument("--min_n", type=int, required=True)
    parser.add_argument("--config", required=True, help="Model configuration file")
    parser.add_argument(
        "--dimension", required=True, help="Evaluation dimension YAML file"
    )
    parser.add_argument("--test_ratio", type=float, required=True)
    parser.add_argument("--max_turns", type=int, required=True)
    args = parser.parse_args(argv)

    if args.min_n <= 0 or args.max_turns <= 0 or not 0 < args.test_ratio <= 1:
        LOGGER.error(
            "Invalid arguments: min_n/max_turns must be > 0 and test_ratio must be in (0, 1].",
        )
        return 1

    simulator = DialogueSimulator(args.config)
    simulator.run_evaluation(
        args.input_character_profile,
        args.script_dir_selection,
        args.min_n,
        args.test_ratio,
        args.output_file,
        args.dimension,
        args.max_turns,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
