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
"""
Generate judgments using Ollama models as judges.

This is a modified version of gen_judgment.py that supports Ollama models.

Usage:
python gen_judgment_ollama.py --judge-model ollama/llama2 --model-list vicuna-7b-v1.3 --mode single
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import requests

import numpy as np
from tqdm import tqdm

from fastchat.llm_judge.common import (
    load_questions,
    load_model_answers,
    load_judge_prompts,
    check_data,
    get_model_list,
    NEED_REF_CATS,
)

# Import and patch fastchat functions
import fastchat.llm_judge.common as common_module


def chat_completion_ollama(
    model, conv, temperature, max_tokens, api_base="http://localhost:11434"
):
    """
    Generate completion using Ollama API.
    Compatible with fastchat's chat_completion interface.
    """
    # Remove 'ollama/' prefix if present
    model_name = model.replace("ollama/", "")

    # Convert conversation to Ollama chat format
    messages = []
    for msg in conv.messages:
        if msg[0] == conv.roles[0]:  # User
            messages.append({"role": "user", "content": msg[1]})
        elif msg[1] is not None:  # Assistant
            messages.append({"role": "assistant", "content": msg[1]})

    # Use chat endpoint
    url = f"{api_base}/api/chat"

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    try:
        response = requests.post(url, json=payload, timeout=120)

        # If chat endpoint fails, try generate endpoint
        if response.status_code == 404:
            # Convert to prompt for generate endpoint
            prompt = "\n\n".join(
                [f"{msg['role']}: {msg['content']}" for msg in messages]
            )
            url = f"{api_base}/api/generate"
            payload = {
                "model": model_name,
                "prompt": prompt,
                "temperature": temperature,
                "options": {"num_predict": max_tokens},
                "stream": False,
            }
            response = requests.post(url, json=payload, timeout=120)

        response.raise_for_status()
        result = response.json()

        # Extract output
        if "message" in result and "content" in result["message"]:
            return result["message"]["content"]
        elif "response" in result:
            return result["response"]
        else:
            return str(result)

    except Exception as e:
        print(f"Error calling Ollama API: {e}")
        return f"ERROR: {str(e)}"


def is_ollama_model(model: str) -> bool:
    """Check if model is an Ollama model."""
    return model.startswith("ollama/") or model in [
        "llama2",
        "mistral",
        "codellama",
        "phi",
        "neural-chat",
    ]


# Monkey-patch fastchat's chat_completion_openai to support Ollama
_original_chat_completion_openai = common_module.chat_completion_openai
_ollama_api_base = "http://localhost:11434"


def patched_chat_completion_openai(model, conv, temperature, max_tokens):
    """Patched version that routes Ollama models appropriately."""
    if is_ollama_model(model):
        return chat_completion_ollama(
            model, conv, temperature, max_tokens, _ollama_api_base
        )
    else:
        return _original_chat_completion_openai(model, conv, temperature, max_tokens)


# Apply the patch
common_module.chat_completion_openai = patched_chat_completion_openai

# Patch model validation by intercepting the validation check
# Store original OPENAI_MODEL_LIST
_original_openai_model_list = getattr(common_module, "OPENAI_MODEL_LIST", [])


# Create a custom list class that accepts any Ollama model
class OllamaAwareModelList(list):
    def __init__(self, original_list):
        super().__init__(original_list)
        self._original = original_list

    def __contains__(self, item):
        # Accept any Ollama model
        if is_ollama_model(str(item)):
            return True
        # Otherwise check original list
        return super().__contains__(item)


# Replace OPENAI_MODEL_LIST with our custom list
common_module.OPENAI_MODEL_LIST = OllamaAwareModelList(_original_openai_model_list)


# Import Judge and other classes after patching
from fastchat.llm_judge.common import (  # noqa: E402
    Judge,
    MatchPair,
    MatchSingle,
    play_a_match_pair,
    play_a_match_single,
)


def make_match(
    questions,
    models,
    model_answers,
    judge,
    baseline_model,
    ref_answers=None,
    multi_turn=False,
):
    matches = []
    for q in questions:
        if multi_turn and len(q["turns"]) != 2:
            continue
        for i in range(len(models)):
            q_id = q["question_id"]
            m_1 = models[i]
            m_2 = baseline_model
            if m_1 == m_2:
                continue
            a_1 = model_answers[m_1][q_id]
            a_2 = model_answers[baseline_model][q_id]
            # Check if reference answers exist for this judge
            if (
                ref_answers is not None
                and judge.model_name in ref_answers
                and q_id in ref_answers[judge.model_name]
            ):
                ref = ref_answers[judge.model_name][q_id]
                match = MatchPair(
                    dict(q),
                    m_1,
                    m_2,
                    a_1,
                    a_2,
                    judge,
                    ref_answer=ref,
                    multi_turn=multi_turn,
                )
            else:
                match = MatchPair(
                    dict(q), m_1, m_2, a_1, a_2, judge, multi_turn=multi_turn
                )
            matches.append(match)
    return matches


def make_match_all_pairs(
    questions,
    models,
    model_answers,
    judge,
    baseline_model=None,
    ref_answers=None,
    multi_turn=False,
):
    matches = []
    for q in questions:
        if multi_turn and len(q["turns"]) != 2:
            continue
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                q_id = q["question_id"]
                m_1 = models[i]
                m_2 = models[j]
                a_1 = model_answers[m_1][q_id]
                a_2 = model_answers[m_2][q_id]
                # Check if reference answers exist for this judge
                if (
                    ref_answers is not None
                    and judge.model_name in ref_answers
                    and q_id in ref_answers[judge.model_name]
                ):
                    ref = ref_answers[judge.model_name][q_id]
                    match = MatchPair(
                        dict(q),
                        m_1,
                        m_2,
                        a_1,
                        a_2,
                        judge,
                        ref_answer=ref,
                        multi_turn=multi_turn,
                    )
                else:
                    match = MatchPair(
                        dict(q), m_1, m_2, a_1, a_2, judge, multi_turn=multi_turn
                    )
                matches.append(match)
    return matches


def make_match_single(
    questions,
    models,
    model_answers,
    judge,
    baseline_model=None,
    ref_answers=None,
    multi_turn=False,
):
    matches = []
    for q in questions:
        if multi_turn and len(q["turns"]) != 2:
            continue
        for i in range(len(models)):
            q_id = q["question_id"]
            m = models[i]
            a = model_answers[m][q_id]
            # Check if reference answers exist for this judge
            if (
                ref_answers is not None
                and judge.model_name in ref_answers
                and q_id in ref_answers[judge.model_name]
            ):
                ref = ref_answers[judge.model_name][q_id]
                matches.append(
                    MatchSingle(
                        dict(q), m, a, judge, ref_answer=ref, multi_turn=multi_turn
                    )
                )
            else:
                matches.append(MatchSingle(dict(q), m, a, judge, multi_turn=multi_turn))
    return matches


def make_judge_pairwise(judge_model, judge_prompts):
    judges = {}
    judges["default"] = Judge(judge_model, judge_prompts["pair-v2"])
    judges["math"] = Judge(judge_model, judge_prompts["pair-math-v1"], ref_based=True)
    judges["default-mt"] = Judge(
        judge_model, judge_prompts["pair-v2-multi-turn"], multi_turn=True
    )
    judges["math-mt"] = Judge(
        judge_model,
        judge_prompts["pair-math-v1-multi-turn"],
        ref_based=True,
        multi_turn=True,
    )
    return judges


def make_judge_single(judge_model, judge_prompts):
    judges = {}
    judges["default"] = Judge(judge_model, judge_prompts["single-v1"])
    judges["math"] = Judge(judge_model, judge_prompts["single-math-v1"], ref_based=True)
    judges["default-mt"] = Judge(
        judge_model, judge_prompts["single-v1-multi-turn"], multi_turn=True
    )
    judges["math-mt"] = Judge(
        judge_model,
        judge_prompts["single-math-v1-multi-turn"],
        ref_based=True,
        multi_turn=True,
    )
    return judges


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="The name of the benchmark question set.",
    )
    parser.add_argument(
        "--judge-file",
        type=str,
        default="data/judge_prompts.jsonl",
        help="The file of judge prompts.",
    )
    parser.add_argument("--judge-model", type=str, default="gpt-4")
    parser.add_argument("--baseline-model", type=str, default="gpt-3.5-turbo")
    parser.add_argument(
        "--mode",
        type=str,
        default="single",
        choices=["pairwise-baseline", "pairwise-all", "single"],
        help=(
            "Evaluation mode. "
            "`pairwise-baseline` runs pairwise comparison against a baseline. "
            "`pairwise-all` runs pairwise comparison between all pairs. "
            "`single` runs single answer grading."
        ),
    )
    parser.add_argument(
        "--model-list",
        type=str,
        nargs="+",
        default=None,
        help="A list of models to be evaluated",
    )
    parser.add_argument(
        "--parallel", type=int, default=1, help="The number of concurrent API calls."
    )
    parser.add_argument(
        "--first-n", type=int, help="A debug option. Only run the first `n` judgments."
    )
    parser.add_argument(
        "--ollama-api-base",
        type=str,
        default="http://localhost:11434",
        help="Ollama API base URL",
    )
    args = parser.parse_args()

    # Set global Ollama API base
    _ollama_api_base = args.ollama_api_base

    question_file = f"data/{args.bench_name}/question.jsonl"
    answer_dir = f"data/{args.bench_name}/model_answer"
    ref_answer_dir = f"data/{args.bench_name}/reference_answer"

    # Load questions
    questions = load_questions(question_file, None, None)

    # Load answers
    model_answers = load_model_answers(answer_dir)
    ref_answers = load_model_answers(ref_answer_dir)

    # Load judge
    judge_prompts = load_judge_prompts(args.judge_file)

    if args.first_n:
        questions = questions[: args.first_n]

    if args.model_list is None:
        models = get_model_list(answer_dir)
    else:
        models = args.model_list

    if args.mode == "single":
        judges = make_judge_single(args.judge_model, judge_prompts)
        play_a_match_func = play_a_match_single
        output_file = (
            f"data/{args.bench_name}/model_judgment/{args.judge_model}_single.jsonl"
        )
        make_match_func = make_match_single
        baseline_model = None
    else:
        judges = make_judge_pairwise(args.judge_model, judge_prompts)
        play_a_match_func = play_a_match_pair
        output_file = (
            f"data/{args.bench_name}/model_judgment/{args.judge_model}_pair.jsonl"
        )
        if args.mode == "pairwise-all":
            make_match_func = make_match_all_pairs
            baseline_model = None
        else:
            make_match_func = make_match
            baseline_model = args.baseline_model

    # Check data, but skip reference answer check for Ollama models
    # (they don't have reference answers in the dataset)
    try:
        check_data(questions, model_answers, ref_answers, models, judges)
    except KeyError:
        if is_ollama_model(args.judge_model):
            print(
                f"Note: No reference answers for {args.judge_model}, using gpt-4 references if available"
            )
            # Use gpt-4 reference answers as fallback for math/reasoning questions
            if "gpt-4" in ref_answers:
                ref_answers[args.judge_model] = ref_answers["gpt-4"]
            else:
                # If no gpt-4 references, disable reference-based judging
                ref_answers = {}
                print(
                    "Warning: No reference answers available, skipping math/reasoning reference checks"
                )
        else:
            raise

    question_math = [q for q in questions if q["category"] in NEED_REF_CATS]
    question_default = [q for q in questions if q["category"] not in NEED_REF_CATS]

    # Make matches
    matches = []
    matches += make_match_func(
        question_default, models, model_answers, judges["default"], baseline_model
    )
    matches += make_match_func(
        question_math,
        models,
        model_answers,
        judges["math"],
        baseline_model,
        ref_answers,
    )
    matches += make_match_func(
        question_default,
        models,
        model_answers,
        judges["default-mt"],
        baseline_model,
        multi_turn=True,
    )
    matches += make_match_func(
        question_math,
        models,
        model_answers,
        judges["math-mt"],
        baseline_model,
        ref_answers,
        multi_turn=True,
    )

    match_stat = {}
    match_stat["bench_name"] = args.bench_name
    match_stat["mode"] = args.mode
    match_stat["judge"] = args.judge_model
    match_stat["baseline"] = baseline_model
    match_stat["model_list"] = models
    match_stat["total_num_questions"] = len(questions)
    match_stat["total_num_matches"] = len(matches)
    match_stat["output_path"] = output_file

    # Show match stats and prompt enter to continue
    print("Stats:")
    print(json.dumps(match_stat, indent=4))
    input("Press Enter to confirm...")

    # Play matches
    if args.parallel == 1:
        for match in tqdm(matches):
            play_a_match_func(match, output_file=output_file)
    else:

        def play_a_match_wrapper(match):
            play_a_match_func(match, output_file=output_file)

        np.random.seed(0)
        np.random.shuffle(matches)

        with ThreadPoolExecutor(args.parallel) as executor:
            for match in tqdm(
                executor.map(play_a_match_wrapper, matches), total=len(matches)
            ):
                pass

    print(f"\nJudgments saved to: {output_file}")
