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
import concurrent.futures
import logging
import math
import re
import sys
import time
from dataclasses import dataclass
from typing import Any

from tqdm import tqdm

from furina_bench.common.io import load_json, load_yaml, save_json
from furina_bench.common.llm import CamelChatClient, load_named_model_configs
from furina_bench.common.paths import project_path, resolve_path
from furina_bench.common.scoring import score_to_points
from furina_bench.common.text import (
    build_dialogue_history,
    language_examples,
    language_motivation,
)


LOGGER = logging.getLogger(__name__)

DEFAULT_RESPONSE_CRITERIA = project_path(
    "furina-bench",
    "configs",
    "customrpbench_response_criteria.yaml",
)
DEFAULT_EVALUATION_CRITERIA = project_path(
    "furina-bench",
    "configs",
    "customrpbench_evaluation_criteria.yaml",
)


def load_criteria_from_yaml(path: str) -> dict[str, Any]:
    return load_yaml(resolve_path(path, project_path("furina-bench")))


RESPONSE_STRATEGY = load_criteria_from_yaml(str(DEFAULT_RESPONSE_CRITERIA))
EVALUATION_STRATEGY = load_criteria_from_yaml(str(DEFAULT_EVALUATION_CRITERIA))


@dataclass(slots=True)
class PairwiseTurnEvaluation:
    data_point_id: str
    dialogue_index: int
    character_name: str
    dimension: str
    history: str
    raw_prompt: str
    test_response: str | None
    baseline_response: str
    judge_response_1: str
    explanation_1: str
    score_1: int
    points_1: float
    judge_response_2: str
    explanation_2: str
    score_2: int
    points_2: float
    thinking_token_count: int = 0

    @property
    def total_points(self) -> float:
        return self.points_1 + self.points_2

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "data_point_id": self.data_point_id,
            "dialogue_index": self.dialogue_index,
            "character_name": self.character_name,
            "dimension": self.dimension,
            "history": self.history,
            "raw_prompt": self.raw_prompt,
            "test_response": self.test_response,
            "baseline_response": self.baseline_response,
            "judge_response_1": self.judge_response_1,
            "explanation_1": self.explanation_1,
            "score_1": self.score_1,
            "points_1": self.points_1,
            "judge_response_2": self.judge_response_2,
            "explanation_2": self.explanation_2,
            "score_2": self.score_2,
            "points_2": self.points_2,
            "total_points": self.total_points,
        }
        if self.thinking_token_count:
            payload["thinking_token_count"] = self.thinking_token_count
        return payload


class RPBenchmarkEvaluator:
    """Evaluate furina-bench with CAMEL-driven generation and pairwise judging."""

    def __init__(
        self,
        test_client: CamelChatClient,
        judge_client: CamelChatClient,
        test_model_name: str,
        judge_model_name: str,
    ) -> None:
        self.test_client = test_client
        self.judge_client = judge_client
        self.test_model_name = test_model_name
        self.judge_model_name = judge_model_name
        self.progress_bar: tqdm | None = None

    def _process_data_chunk(
        self,
        chunk: list[dict[str, Any]],
        _: int,
    ) -> list[dict[str, Any]]:
        chunk_results = []
        for data_point in chunk:
            chunk_results.extend(self.evaluate_data_point(data_point))
            if self.progress_bar:
                self.progress_bar.update(1)
        return chunk_results

    @staticmethod
    def _split_profiles(
        character_profiles: dict[str, Any],
    ) -> tuple[Any, Any]:
        profiles = list(character_profiles.values())
        if len(profiles) >= 2:
            return profiles[0], profiles[1]
        if len(profiles) == 1:
            return profiles[0], ""
        return "", ""

    def create_rp_prompt(
        self,
        data_point: dict[str, Any],
        dialogue_item: dict[str, Any],
        history: str,
    ) -> str:
        language = data_point.get("language", "English")
        my_profile, other_profile = self._split_profiles(
            data_point.get("character_profiles", {}),
        )
        dimension = dialogue_item.get("dimension", "CR")
        dimension_strategy = RESPONSE_STRATEGY.get(dimension, RESPONSE_STRATEGY["CR"])

        prompt = f"""
You are role-playing a character based on the following profile. Use colloquial language to respond.
If My profile is in English, please respond in English.
If My profile is in Chinese, please respond in Chinese.

# World view
{data_point.get("world_view", "")}

# My profile
{my_profile}

# Other Character profiles
{other_profile}

# My motivation
{language_motivation(language)}

# Dialogue History
{history}

# Reply Strategy
{dimension_strategy}

# Response Format
Each response consists of an action (optional) and a sentence without the speaker's name in the beginning like <Name>:.
Add () outside the action.
Here are some examples:
{language_examples(language)}

[IMPORTANT!] Please do not use fixed and repeated sentences similar to the dialogue history.

# Response (only one sentence in {language} without any explanation):
"""
        return prompt.strip()

    @staticmethod
    def create_judge_prompt(
        history: str,
        response1: str,
        response2: str,
        dimension_strategy: str,
        character_profile: list[Any],
        model1_name: str = "Model 1",
        model2_name: str = "Model 2",
    ) -> str:
        prompt = f"""You are a judge for an AI NPC system. Compare two responses with the provided chat criteria and give a final score.

# Provided chat criteria
{dimension_strategy}

# Dialogue history
{history}

# Character profiles
{character_profile}

# {model1_name}
response: {response1}

# {model2_name}
response: {response2}

# Scoring Guidelines
- 1: Strong preference for {model1_name}
- 2: Moderate preference for {model1_name}
- 3: Tie
- 4: Moderate preference for {model2_name}
- 5: Strong preference for {model2_name}

# Output format
Explanation: <detailed explanation of the choice including specific strengths and weaknesses>
Score: <1, 2, 3, 4, or 5>
"""
        return prompt.strip()

    @staticmethod
    def parse_judge_response(response: str) -> tuple[str, int]:
        explanation = ""
        score = 3

        explanation_match = re.search(
            r"Explanation:\s*(.*?)(?=\n\s*Score:|$)",
            response,
            re.DOTALL | re.IGNORECASE,
        )
        if explanation_match:
            explanation = explanation_match.group(1).strip()

        score_match = re.search(r"Score:\s*(\d+)", response, re.IGNORECASE)
        if score_match:
            parsed = int(score_match.group(1))
            score = parsed if 1 <= parsed <= 5 else 3

        return explanation, score

    def _evaluate_pair(
        self,
        history: str,
        response_a: str,
        response_b: str,
        dimension_strategy: str,
        profiles: list[Any],
        first_name: str,
        second_name: str,
        test_model_first: bool,
    ) -> tuple[str, str, int, float]:
        prompt = self.create_judge_prompt(
            history,
            response_a,
            response_b,
            dimension_strategy,
            profiles,
            first_name,
            second_name,
        )
        judge_response = self.judge_client.generate_response(prompt) or ""
        explanation, score = self.parse_judge_response(judge_response)
        points = score_to_points(score, test_model_first=test_model_first)
        return judge_response, explanation, score, points

    def _evaluate_turn(
        self,
        data_point: dict[str, Any],
        dialogue_index: int,
        dialogue_item: dict[str, Any],
    ) -> PairwiseTurnEvaluation:
        dialogue = data_point.get("dialogue", [])
        history = build_dialogue_history(dialogue, dialogue_index)
        rp_prompt = self.create_rp_prompt(data_point, dialogue_item, history)
        test_response, thinking_count = (
            self.test_client.generate_response_with_thinking_count(rp_prompt)
        )
        baseline_response = dialogue_item.get(
            "baseline", dialogue_item.get("message", "")
        )
        dimension = dialogue_item.get("dimension", "CR")
        dimension_strategy = EVALUATION_STRATEGY.get(
            dimension, EVALUATION_STRATEGY["CR"]
        )
        character_profiles = list(data_point.get("character_profiles", {}).values())

        judge_response_1, explanation_1, score_1, points_1 = self._evaluate_pair(
            history,
            test_response or "",
            baseline_response,
            dimension_strategy,
            character_profiles,
            "Test Model",
            "Baseline",
            test_model_first=True,
        )
        judge_response_2, explanation_2, score_2, points_2 = self._evaluate_pair(
            history,
            baseline_response,
            test_response or "",
            dimension_strategy,
            character_profiles,
            "Baseline",
            "Test Model",
            test_model_first=False,
        )

        return PairwiseTurnEvaluation(
            data_point_id=data_point.get("model_name", "unknown"),
            dialogue_index=dialogue_index,
            character_name=data_point.get("character_name", ""),
            dimension=dimension,
            history=history,
            raw_prompt=rp_prompt,
            test_response=test_response,
            baseline_response=baseline_response,
            judge_response_1=judge_response_1,
            explanation_1=explanation_1,
            score_1=score_1,
            points_1=points_1,
            judge_response_2=judge_response_2,
            explanation_2=explanation_2,
            score_2=score_2,
            points_2=points_2,
            thinking_token_count=thinking_count,
        )

    def evaluate_data_point(self, data_point: dict[str, Any]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for index, item in enumerate(data_point.get("dialogue", [])):
            if "model" not in item:
                continue
            results.append(self._evaluate_turn(data_point, index, item).to_dict())
            time.sleep(0.1)
        return results

    def calculate_dimension_statistics(
        self,
        all_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        dimension_stats: dict[str, dict[str, float]] = {}
        max_score = score_to_points(1, test_model_first=True)
        total_evaluations = len(all_results)

        for result in all_results:
            dimension = result["dimension"]
            stats = dimension_stats.setdefault(
                dimension, {"total_points": 0.0, "count": 0}
            )
            stats["total_points"] += result["total_points"]
            stats["count"] += 1

        average_evaluations_per_dimension = (
            total_evaluations / len(dimension_stats) if dimension_stats else 0.0
        )
        weighted_total = 0.0
        dimension_summary = {}

        for dimension, stats in dimension_stats.items():
            avg_score = (
                stats["total_points"] / stats["count"] if stats["count"] else 0.0
            )
            weighted_score = avg_score * average_evaluations_per_dimension
            weighted_total += weighted_score
            dimension_max_score = stats["count"] * max_score * 2
            dimension_summary[dimension] = {
                "total_points": stats["total_points"],
                "count": stats["count"],
                "avg_score": avg_score,
                "original_weight": stats["count"] / total_evaluations
                if total_evaluations
                else 0.0,
                "weighted_score": weighted_score,
                "final_score": (
                    (stats["total_points"] / dimension_max_score) * 100
                    if dimension_max_score
                    else 0.0
                ),
                "max_possible_score": dimension_max_score,
            }

        return {
            "dimension_breakdown": dimension_summary,
            "weighted_total_score": weighted_total,
            "average_evaluations_per_dimension": average_evaluations_per_dimension,
            "max_possible_score": total_evaluations * max_score * 2,
        }

    def _build_summary(
        self,
        all_results: list[dict[str, Any]],
        concurrency_used: int | None = None,
    ) -> dict[str, Any]:
        max_score = score_to_points(1, test_model_first=True)
        total_points = sum(result["total_points"] for result in all_results)
        total_evaluations = len(all_results)
        dimension_stats = self.calculate_dimension_statistics(all_results)
        max_possible_score = total_evaluations * max_score * 2
        final_score_percentage = (
            (dimension_stats["weighted_total_score"] / max_possible_score) * 100
            if max_possible_score
            else 0.0
        )

        summary = {
            "total_evaluations": total_evaluations,
            "total_points": total_points,
            "max_possible_score": max_possible_score,
            "weighted_total_score": dimension_stats["weighted_total_score"],
            "final_score": final_score_percentage,
            "average_evaluations_per_dimension": dimension_stats[
                "average_evaluations_per_dimension"
            ],
            "dimension_breakdown": dimension_stats["dimension_breakdown"],
            "test_model": self.test_model_name,
            "judge_model": self.judge_model_name,
            "detailed_results": all_results,
        }
        if concurrency_used is not None:
            summary["concurrency_used"] = concurrency_used
        return summary

    def evaluate_benchmark_concurrent(
        self,
        benchmark_data: list[dict[str, Any]],
        concurrency: int = 4,
    ) -> dict[str, Any]:
        total_data_points = len(benchmark_data)
        chunk_size = max(1, math.ceil(total_data_points / max(1, concurrency)))
        data_chunks = [
            benchmark_data[index : index + chunk_size]
            for index in range(0, total_data_points, chunk_size)
        ]

        print(f"Start to evaluate {total_data_points} data points...")
        print(
            f"Using {len(data_chunks)} concurrent threads, each processing about {chunk_size} data points"
        )

        self.progress_bar = tqdm(
            total=total_data_points,
            desc="Evaluation Progress",
            unit="data point",
        )
        all_results: list[dict[str, Any]] = []

        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(data_chunks)
            ) as executor:
                future_to_chunk = {
                    executor.submit(self._process_data_chunk, chunk, index): index
                    for index, chunk in enumerate(data_chunks)
                }
                for future in concurrent.futures.as_completed(future_to_chunk):
                    chunk_id = future_to_chunk[future]
                    try:
                        all_results.extend(future.result())
                    except Exception as exc:
                        print(
                            f"There is an error when processing chunk {chunk_id}: {exc}"
                        )
        finally:
            if self.progress_bar:
                self.progress_bar.close()
            self.progress_bar = None

        return self._build_summary(all_results, concurrency_used=len(data_chunks))

    def evaluate_benchmark(
        self, benchmark_data: list[dict[str, Any]]
    ) -> dict[str, Any]:
        print(f"Total {len(benchmark_data)} data points...")
        all_results: list[dict[str, Any]] = []
        for data_point in tqdm(benchmark_data, desc="Evaluation Progress"):
            try:
                all_results.extend(self.evaluate_data_point(data_point))
            except Exception as exc:
                print(f"There is an error when evaluating data point: {exc}")
        return self._build_summary(all_results)


def load_benchmark_data(file_path: str) -> list[dict[str, Any]]:
    data = load_json(resolve_path(file_path, project_path("furina-bench")))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "data" in data:
        return data["data"]
    raise ValueError("Unsupported benchmark data format")


def save_summary(results: dict[str, Any], summary_path: str) -> None:
    summary = {
        "test_model": results["test_model"],
        "judge_model": results["judge_model"],
        "total_evaluations": results["total_evaluations"],
        "total_points": results["total_points"],
        "max_possible_score": results["max_possible_score"],
        "weighted_total_score": results["weighted_total_score"],
        "final_score": results["final_score"],
        "average_evaluations_per_dimension": results[
            "average_evaluations_per_dimension"
        ],
        "dimension_breakdown": results["dimension_breakdown"],
    }

    summary_file = resolve_path(summary_path, project_path("furina-bench"))
    if summary_file.exists():
        try:
            existing = load_json(summary_file)
            if not isinstance(existing, list):
                existing = [existing]
        except Exception:
            existing = []
    else:
        existing = []

    existing.append(summary)
    save_json(summary_file, existing)


def build_evaluator(
    config_path: str,
    test_model: str,
    judge_model: str,
) -> RPBenchmarkEvaluator:
    configs = load_named_model_configs(config_path)
    try:
        test_config = configs[test_model]
        judge_config = configs[judge_model]
    except KeyError as exc:
        raise ValueError(f"Model '{exc.args[0]}' not found in config file") from exc

    return RPBenchmarkEvaluator(
        test_client=CamelChatClient(test_config, name="Test Model"),
        judge_client=CamelChatClient(judge_config, name="Judge Model"),
        test_model_name=test_model,
        judge_model_name=judge_model,
    )


def _print_result_summary(results: dict[str, Any], args: argparse.Namespace) -> None:
    print("Evaluation completed!")
    print(f"Test Model: {args.test_model}")
    print(f"Judge Model: {args.judge_model}")
    print(f"Total Evaluations: {results['total_evaluations']}")
    print(f"Total Points: {results['total_points']:.2f}")
    print(f"Weighted Total Score: {results['weighted_total_score']:.2f}")
    print(f"Max Possible Score: {results['max_possible_score']:.2f}")
    print(f"Final Score: {results['final_score']:.2f}")
    print(
        "Average Evaluations per Dimension: "
        f"{results['average_evaluations_per_dimension']:.2f}"
    )
    print("\nDimension Breakdown:")
    for dimension, stats in results["dimension_breakdown"].items():
        print(
            f"  {dimension}: Total Points={stats['total_points']:.2f}, "
            f"Count={stats['count']}, Average Score={stats['avg_score']:.3f}"
        )
        print(
            f"    Original Weight={stats['original_weight']:.3f}, "
            f"Weighted Score={stats['weighted_score']:.3f}"
        )
        print(f"    Max Possible Score={stats['max_possible_score']:.2f}")
        print(f"    Final Score={stats['final_score']:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="furina-bench evaluation")
    parser.add_argument(
        "--config",
        default=str(project_path("furina-bench", "configs", "models.yaml")),
        help="Path to model configuration YAML file",
    )
    parser.add_argument(
        "--test_model", required=True, help="Test model name from config"
    )
    parser.add_argument(
        "--judge_model", required=True, help="Judge model name from config"
    )
    parser.add_argument(
        "--dataset", required=True, help="Path to the dataset JSON file"
    )
    parser.add_argument(
        "--output", required=True, help="Output file path for detailed results"
    )
    parser.add_argument(
        "--summary", required=True, help="Summary file path for final scores"
    )
    parser.add_argument(
        "--concurrency", type=int, default=1, help="Number of worker threads"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    try:
        evaluator = build_evaluator(args.config, args.test_model, args.judge_model)
        print(f"Successfully loaded the test model config: {args.test_model}")
        print(f"Successfully loaded the judge model config: {args.judge_model}")
    except Exception as exc:
        print(f"There is an error when loading the model config: {exc}")
        return 1

    print("Load benchmark data...")
    benchmark_data = load_benchmark_data(args.dataset)
    print(f"Successfully loaded {len(benchmark_data)} data points")
    print("Start evaluation...")

    if args.concurrency == 1:
        results = evaluator.evaluate_benchmark(benchmark_data)
    else:
        results = evaluator.evaluate_benchmark_concurrent(
            benchmark_data, args.concurrency
        )

    output_path = resolve_path(args.output, project_path("furina-bench"))
    save_json(output_path, results)
    save_summary(results, args.summary)
    _print_result_summary(results, args)
    print(f"\nDetailed results saved to: {output_path}")
    print(
        f"Summary saved to: {resolve_path(args.summary, project_path('furina-bench'))}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
