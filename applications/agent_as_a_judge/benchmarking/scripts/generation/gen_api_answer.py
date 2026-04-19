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
"""Generate answers with GPT-4, Anthropic, Palm, or Ollama models

Usage:
python3 gen_api_answer.py --model gpt-3.5-turbo
python3 gen_api_answer.py --model ollama/llama2 --ollama-api-base http://localhost:11434
"""

import argparse
import json
import os
import time
import concurrent.futures
import requests

import openai
import shortuuid
import tqdm

from fastchat.llm_judge.common import (
    load_questions,
    temperature_config,
    chat_completion_openai,
    chat_completion_anthropic,
    chat_completion_palm,
)
from fastchat.llm_judge.gen_model_answer import reorg_answer_file
from fastchat.model.model_adapter import get_conversation_template, ANTHROPIC_MODEL_LIST


def chat_completion_ollama(
    model, conv, temperature, max_tokens, api_base="http://localhost:11434"
):
    """
    Generate completion using Ollama API.

    Args:
        model: Model name (with or without 'ollama/' prefix)
        conv: Conversation template
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        api_base: Ollama API base URL

    Returns:
        Generated text output
    """
    # Remove 'ollama/' prefix if present
    model_name = model.replace("ollama/", "")

    # Convert conversation to Ollama chat format
    messages = []
    for i, msg in enumerate(conv.messages):
        if msg[0] == conv.roles[0]:  # User
            messages.append({"role": "user", "content": msg[1]})
        elif msg[1] is not None:  # Assistant (skip None messages)
            messages.append({"role": "assistant", "content": msg[1]})

    # Try chat endpoint first (newer API)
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

        # If chat endpoint fails, try generate endpoint (older API)
        if response.status_code == 404:
            url = f"{api_base}/api/generate"
            prompt = conv.get_prompt()
            payload = {
                "model": model_name,
                "prompt": prompt,
                "temperature": temperature,
                "options": {
                    "num_predict": max_tokens,
                },
                "stream": False,
            }
            response = requests.post(url, json=payload, timeout=120)

        response.raise_for_status()
        result = response.json()

        # Extract output from response
        if "message" in result and "content" in result["message"]:
            output = result["message"]["content"]
        elif "response" in result:
            output = result["response"]
        else:
            output = str(result)

        return output
    except requests.exceptions.RequestException as e:
        print(f"Error calling Ollama API ({url}): {e}")
        return f"ERROR: {str(e)}"
    except json.JSONDecodeError as e:
        print(f"Error parsing Ollama response: {e}")
        return "ERROR: Invalid JSON response"


def is_ollama_model(model: str) -> bool:
    """Check if model is an Ollama model."""
    return model.startswith("ollama/") or model in [
        "llama2",
        "mistral",
        "codellama",
        "phi",
        "neural-chat",
    ]


def get_answer(
    question: dict,
    model: str,
    num_choices: int,
    max_tokens: int,
    answer_file: str,
    ollama_api_base: str = "http://localhost:11434",
):
    assert not (
        args.force_temperature is not None and "required_temperature" in question.keys()
    )
    if args.force_temperature is not None:
        temperature = args.force_temperature
    elif "required_temperature" in question.keys():
        temperature = question["required_temperature"]
    elif question["category"] in temperature_config:
        temperature = temperature_config[question["category"]]
    else:
        temperature = 0.7

    choices = []
    chat_state = None  # for palm-2 model
    for i in range(num_choices):
        conv = get_conversation_template(model)

        turns = []
        for j in range(len(question["turns"])):
            conv.append_message(conv.roles[0], question["turns"][j])
            conv.append_message(conv.roles[1], None)

            if model in ANTHROPIC_MODEL_LIST:
                output = chat_completion_anthropic(model, conv, temperature, max_tokens)
            elif model == "palm-2-chat-bison-001":
                chat_state, output = chat_completion_palm(
                    chat_state, model, conv, temperature, max_tokens
                )
            elif is_ollama_model(model):
                output = chat_completion_ollama(
                    model, conv, temperature, max_tokens, ollama_api_base
                )
            else:
                output = chat_completion_openai(model, conv, temperature, max_tokens)

            conv.update_last_message(output)
            turns.append(output)

        choices.append({"index": i, "turns": turns})

    # Dump answers
    answer = {
        "question_id": question["question_id"],
        "answer_id": shortuuid.uuid(),
        "model_id": model,
        "choices": choices,
        "tstamp": time.time(),
    }

    os.makedirs(os.path.dirname(answer_file), exist_ok=True)
    with open(answer_file, "a") as fout:
        fout.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bench-name",
        type=str,
        default="mt_bench",
        help="The name of the benchmark question set.",
    )
    parser.add_argument("--answer-file", type=str, help="The output answer file.")
    parser.add_argument("--model", type=str, default="gpt-3.5-turbo")
    parser.add_argument(
        "--num-choices",
        type=int,
        default=1,
        help="How many completion choices to generate.",
    )
    parser.add_argument(
        "--force-temperature", type=float, help="Forcibly set a sampling temperature."
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="The maximum number of new generated tokens.",
    )
    parser.add_argument(
        "--question-begin",
        type=int,
        help="A debug option. The begin index of questions.",
    )
    parser.add_argument(
        "--question-end", type=int, help="A debug option. The end index of questions."
    )
    parser.add_argument(
        "--parallel", type=int, default=1, help="The number of concurrent API calls."
    )
    parser.add_argument("--openai-api-base", type=str, default=None)
    parser.add_argument(
        "--ollama-api-base",
        type=str,
        default="http://localhost:11434",
        help="Ollama API base URL (default: http://localhost:11434)",
    )
    args = parser.parse_args()

    if args.openai_api_base is not None:
        openai.api_base = args.openai_api_base

    question_file = f"data/{args.bench_name}/question.jsonl"
    questions = load_questions(question_file, args.question_begin, args.question_end)

    if args.answer_file:
        answer_file = args.answer_file
    else:
        answer_file = f"data/{args.bench_name}/model_answer/{args.model}.jsonl"
    print(f"Output to {answer_file}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = []
        for question in questions:
            future = executor.submit(
                get_answer,
                question,
                args.model,
                args.num_choices,
                args.max_tokens,
                answer_file,
                args.ollama_api_base,
            )
            futures.append(future)

        for future in tqdm.tqdm(
            concurrent.futures.as_completed(futures), total=len(futures)
        ):
            future.result()

    reorg_answer_file(answer_file)
