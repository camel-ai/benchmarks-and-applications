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
"""Evaluate the single CAMEL agent with HotpotQA search."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import logging
import re
import shlex
import string
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camel.models import ModelFactory
from camel.toolkits import FunctionTool

from camel_harness.harness.single import LOCAL_MODEL_PLATFORM, LOCAL_MODEL_TYPE
from camel_harness.harness.multi import run_multi
from camel_harness.harness.single import run_single
from camel_harness.harness.tool import run_tool
from camel_harness.tool.search import configure_search, search_engine


class IgnoreCamelLocalModelWarning(logging.Filter):
    """Drop CAMEL's warning for the fixed local model type."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not (
            record.levelno == logging.WARNING
            and "Unknown model 'local': context window size not defined" in message
        )


SYSTEM_MESSAGE = "You are a helpful assistant."

SIMPLE_RESEARCH_PROMPT = """Analyze the task and decompose it into subtasks if the task requires multiple searches.

Objective:
{question}

List the subtasks as a numbered list (no tags). Each subtask should be concise, concrete, and achievable.
Ensure that the task plan is created without asking any questions. Be specific and clear.

Given a subtask, complete it by either searching the internet if external information is needed, or answering directly if you already know the answer. Provide a concise summary of your findings or answer.

Revise the task list based on the search result above.
Original question: {question}

Guidelines:
- Build on previous findings. If candidates were found, verify them against remaining criteria.
- If a subtask failed, try a different approach (e.g., search for specific candidate + criterion).
- Provide the final answer when you have enough information.

After the final tool response, return ONLY a JSON object on a single line (no markdown, no code fences), exactly with these keys:
- justification: string (1-2 short sentences)
- answer: string (the final answer span only)

Constraints:
- Do not include any extra keys.
- Do not include any extra text before/after the JSON.
- For yes/no questions, answer must be exactly "Yes" or "No".

Example (format only):
{{"justification":"Both Scott Derrickson and Ed Wood were American.", "answer":"Yes"}}"""

DEFAULT_WORKER_SYSTEM_MESSAGE = """You are a helpful search agent. Given a subtask, complete it by searching the internet if external information is needed.

Provide a concise summary of your findings or answer.
All your findings should be based on your searching results.
If you cannot find relevant information, tell the user that you do not know and the subtask is not answerable."""

JUDGE_SYSTEM_MESSAGE = """You are a helpful assistant acting as an impartial judge.
Your job is to evaluate whether a candidate answer is correct for a given question,
by comparing it to the reference answer(s). Be strict about factual correctness."""

JUDGE_PROMPT = """You will be given:
- Question
- Reference Answer(s): one or more acceptable answers
- Candidate Answer: the model's answer

Decide if the Candidate Answer should be marked correct.

Judging rules:
1) Treat as CORRECT if the candidate is semantically equivalent to any reference answer.
   - Accept aliases, paraphrases, different formatting, and minor wording differences.
   - For entity answers, accept common alternative names (e.g., "NYC" vs "New York City").
2) Treat as INCORRECT if the candidate:
   - names a different entity, date, number, or location than the reference;
   - contradicts the reference;
   - is too vague to uniquely match the reference (unless the reference is also vague);
   - claims it cannot be answered / "I don't know" when a reference exists.
3) If the candidate includes extra information:
   - Ignore extra details IF they are consistent with the reference.
   - Mark INCORRECT if any extra detail is clearly false or contradicts the reference.
4) If the answer type is YES/NO, the polarity must match exactly.
5) If multiple reference answers are provided, matching ANY one is sufficient.

Return JSON only:
{{"verdict": true|false, "confidence": "low"|"medium"|"high", "brief_reason": "1-2 sentences"}}

Question: {question}
Reference Answer(s): {gold_answer}
Candidate Answer: {pred_answer}"""


def main() -> None:
    args = parse_args()
    install_camel_warning_filter()
    args.output.mkdir(parents=True, exist_ok=True)
    write_command(args.output / "command.txt")
    examples = load_examples(args.dataset_path, args.limit, args.offset)
    results_path = args.output / "results.jsonl"
    summary_path = args.output / "summary.json"
    worker_count = max(1, args.n_workers)

    configure_search(
        db_path=args.index_dir,
        sglang_url=args.embedding_url,
        sglang_model=args.embedding_model,
    )

    model_config = make_model_config(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        enable_thinking=args.enable_thinking,
    )
    judge_model_config = make_model_config(
        temperature=0.0,
        max_tokens=args.judge_max_tokens,
        enable_thinking=args.judge_enable_thinking,
    )
    worker_state = threading.local()

    def get_worker_models() -> tuple[Any, Any]:
        if not hasattr(worker_state, "model"):
            worker_state.model = create_local_model(
                model_url=args.model_url,
                api_key=args.api_key,
                model_config=model_config,
            )
            worker_state.judge_model = create_local_model(
                model_url=args.judge_model_url or args.model_url,
                api_key=args.judge_api_key or args.api_key,
                model_config=judge_model_config,
            )
        return worker_state.model, worker_state.judge_model

    def run_worker(idx: int, example: dict[str, Any]) -> dict[str, Any]:
        model, judge_model = get_worker_models()
        return evaluate_example(
            idx=idx,
            example=example,
            mode=args.mode,
            model=model,
            model_url=args.model_url,
            judge_model=judge_model,
            judge_model_url=args.judge_model_url or args.model_url,
            max_iteration=args.max_iteration,
        )

    records = []
    write_results(results_path, records)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_example = {
            executor.submit(run_worker, idx + args.offset, example): (
                idx + args.offset,
                example,
            )
            for idx, example in enumerate(examples)
        }
        for done, future in enumerate(as_completed(future_to_example), start=1):
            idx, example = future_to_example[future]
            try:
                record = future.result()
            except Exception as exc:
                record = error_record(idx, example, exc)

            records.append(record)
            write_results(results_path, records)
            write_summary(summary_path, records, total_requested=len(examples))

            print(
                f"[{done}/{len(examples)}] "
                f"em={int(record.get('exact_match', False))} "
                f"f1={record.get('f1', 0.0):.3f} "
                f"judge={record.get('correct_llm')} "
                f"id={record.get('id')}"
            )

    summary = write_summary(summary_path, records, total_requested=len(examples))
    print(json.dumps(summary, ensure_ascii=False, indent=4))


def install_camel_warning_filter() -> None:
    warning_filter = IgnoreCamelLocalModelWarning()
    root_logger = logging.getLogger()
    if root_logger.handlers:
        for handler in root_logger.handlers:
            handler.addFilter(warning_filter)
    else:
        root_logger.addFilter(warning_filter)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        default="data/hotpotqa/hotpot_dev_distractor_v1.json",
        help="HotpotQA distractor JSON path.",
    )
    parser.add_argument("--index-dir", default="data/hotpotqa/faiss_hotpotqa")
    parser.add_argument("--embedding-url", default="http://localhost:30001")
    parser.add_argument("--embedding-model", default="Qwen/Qwen3-Embedding-8B")
    parser.add_argument("--model-url", default="http://localhost:30000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--mode", choices=("single", "multi", "tool"), default="single")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--n-workers",
        "--n_workers",
        dest="n_workers",
        type=int,
        default=1,
        help="Number of parallel evaluations.",
    )
    parser.add_argument("--max-iteration", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--judge-model-url", default=None)
    parser.add_argument("--judge-api-key", default=None)
    parser.add_argument("--judge-max-tokens", type=int, default=4096)
    parser.add_argument("--judge-enable-thinking", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("local/evaluation/hotpotqa_smoke"),
        help="Output directory. Results are written as results.jsonl and summary.json.",
    )
    return parser.parse_args()


def make_model_config(
    temperature: float,
    max_tokens: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if not enable_thinking:
        config["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return config


def create_local_model(
    model_url: str,
    api_key: str,
    model_config: dict[str, Any],
) -> Any:
    return ModelFactory.create(
        model_platform=LOCAL_MODEL_PLATFORM,
        model_type=LOCAL_MODEL_TYPE,
        model_config_dict=copy.deepcopy(model_config),
        url=model_url,
        api_key=api_key,
    )


def write_command(command_path: Path) -> None:
    command = " ".join(shlex.quote(part) for part in [sys.executable, *sys.argv])
    command_path.write_text(command + "\n", encoding="utf-8")


def load_examples(path: str, limit: int, offset: int) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as dataset_file:
        data = json.load(dataset_file)
    return data[offset : offset + limit]


def evaluate_example(
    idx: int,
    example: dict[str, Any],
    mode: str,
    model: Any,
    model_url: str,
    judge_model: Any,
    judge_model_url: str,
    max_iteration: int,
) -> dict[str, Any]:
    question = example["question"]
    gold = example["answer"]
    agent_input = (
        question
        if mode in ("multi", "tool")
        else SIMPLE_RESEARCH_PROMPT.format(question=question)
    )

    try:
        if mode == "multi":
            result = run_multi(
                task=agent_input,
                main_model=model,
                worker_model=model,
                model_url=model_url,
                task_tools=[FunctionTool(search_engine)],
                max_iteration=max_iteration,
                worker_max_iteration=max_iteration,
                worker_system_message=DEFAULT_WORKER_SYSTEM_MESSAGE,
            )
        elif mode == "tool":
            result = run_tool(
                task=agent_input,
                main_model=model,
                worker_model=model,
                model_url=model_url,
                task_tools=[FunctionTool(search_engine)],
                max_rounds=max_iteration,
                worker_max_iteration=max_iteration,
                worker_system_message=DEFAULT_WORKER_SYSTEM_MESSAGE,
            )
        else:
            result = run_single(
                task=agent_input,
                model=model,
                model_url=model_url,
                system_message=SYSTEM_MESSAGE,
                tools=[FunctionTool(search_engine)],
                max_iteration=max_iteration,
            )
        pred_raw = result["final_answer"]
        prediction = extract_answer(pred_raw) or pred_raw.strip()
        judge = judge_answer(
            question=question,
            gold_answer=gold,
            prediction=prediction,
            judge_model=judge_model,
            judge_model_url=judge_model_url,
        )
        return {
            "idx": idx,
            "id": example["_id"],
            "question": question,
            "gold_answer": gold,
            "prediction": prediction,
            "pred_raw": pred_raw,
            "agent_input": agent_input,
            "exact_match": exact_match(prediction, gold),
            "f1": f1_score(prediction, gold),
            "correct_llm": judge["correct_llm"],
            "judge_confidence": judge["judge_confidence"],
            "judge_reason": judge["judge_reason"],
            "judge_raw": judge["judge_raw"],
            "terminated": result["terminated"],
            "info": result["info"],
            "messages": result["messages"],
            "subagent_messages": result.get("subagent_messages", []),
            "multi_agent_trace": result.get("multi_agent_trace", []),
            "tool_history": result.get("tool_history", []),
            "state_sequence": result.get("state_sequence", []),
            "rounds": result.get("rounds"),
        }
    except Exception as exc:
        partial_result = getattr(exc, "partial_result", {})
        return {
            "idx": idx,
            "id": example.get("_id"),
            "question": question,
            "gold_answer": gold,
            "prediction": "",
            "pred_raw": "",
            "agent_input": agent_input,
            "exact_match": False,
            "f1": 0.0,
            "correct_llm": False,
            "judge_confidence": "error",
            "judge_reason": "",
            "judge_raw": "",
            "error": f"{type(exc).__name__}: {exc}",
            "messages": partial_result.get("messages", []),
            "subagent_messages": partial_result.get("subagent_messages", []),
            "multi_agent_trace": partial_result.get("multi_agent_trace", []),
            "tool_history": partial_result.get("tool_history", []),
            "state_sequence": partial_result.get("state_sequence", []),
            "rounds": partial_result.get("rounds"),
        }


def error_record(
    idx: int, example: dict[str, Any], exc: BaseException
) -> dict[str, Any]:
    question = example.get("question", "")
    return {
        "idx": idx,
        "id": example.get("_id"),
        "question": question,
        "gold_answer": example.get("answer", ""),
        "prediction": "",
        "pred_raw": "",
        "agent_input": SIMPLE_RESEARCH_PROMPT.format(question=question),
        "exact_match": False,
        "f1": 0.0,
        "correct_llm": False,
        "judge_confidence": "error",
        "judge_reason": "",
        "judge_raw": "",
        "error": f"{type(exc).__name__}: {exc}",
        "messages": [],
        "subagent_messages": [],
        "multi_agent_trace": [],
        "tool_history": [],
        "state_sequence": [],
        "rounds": None,
    }


ANSWER_LINE_RE = re.compile(
    r'^\s*["\']?answer["\']?\s*[:=]\s*["\']?(?P<answer>.+?)["\']?\s*,?\s*$',
    re.IGNORECASE,
)


def extract_answer(pred_raw: str) -> str | None:
    """Extract the final answer using single-mode conventions."""
    if not pred_raw:
        return None

    text = pred_raw.strip()
    if text.startswith("{") and text.endswith("}"):
        for parser in (json.loads, ast.literal_eval):
            try:
                obj = parser(text)
                if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                    return obj["answer"].strip()
            except Exception:
                pass

    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        blob = text[first : last + 1]
        for parser in (json.loads, ast.literal_eval):
            try:
                obj = parser(blob)
                if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
                    return obj["answer"].strip()
            except Exception:
                pass

    for line in text.splitlines():
        match = ANSWER_LINE_RE.match(line)
        if match:
            return match.group("answer").strip()

    for line in reversed(text.splitlines()):
        if "final answer" in line.lower():
            _, _, tail = line.partition(":")
            tail = tail.strip()
            if tail:
                return tail

    return None


def judge_answer(
    question: str,
    gold_answer: str,
    prediction: str,
    judge_model: Any,
    judge_model_url: str,
) -> dict[str, Any]:
    if not prediction.strip():
        return {
            "correct_llm": False,
            "judge_confidence": "high",
            "judge_reason": (
                "Candidate answer is empty; marked incorrect without "
                "invoking the LLM judge."
            ),
            "judge_raw": "",
        }

    prompt = JUDGE_PROMPT.format(
        question=question,
        gold_answer=gold_answer,
        pred_answer=prediction,
    )
    try:
        result = run_single(
            task=prompt,
            model=judge_model,
            model_url=judge_model_url,
            system_message=JUDGE_SYSTEM_MESSAGE,
        )
        content = result["final_answer"]
        if "</think>" in content:
            content = content.split("</think>")[-1]
        start = content.find("{")
        end = content.rfind("}")
        parsed = json.loads(content[start : end + 1])
        return {
            "correct_llm": bool(parsed.get("verdict", False)),
            "judge_confidence": parsed.get("confidence", "unknown"),
            "judge_reason": parsed.get("brief_reason", ""),
            "judge_raw": result["final_answer"],
        }
    except Exception as exc:
        return {
            "correct_llm": False,
            "judge_confidence": "error",
            "judge_reason": f"{type(exc).__name__}: {exc}",
            "judge_raw": "",
        }


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)


def f1_score(prediction: str, gold: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    common = Counter(prediction_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if len(prediction_tokens) == 0 or len(gold_tokens) == 0:
        return float(prediction_tokens == gold_tokens)
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def write_summary(
    summary_path: Path,
    records: list[dict[str, Any]],
    total_requested: int,
) -> dict[str, Any]:
    summary = summarize(records, total_requested=total_requested)
    tmp_path = summary_path.with_suffix(summary_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )
    tmp_path.replace(summary_path)
    return summary


def write_results(results_path: Path, records: list[dict[str, Any]]) -> None:
    sorted_records = sorted(records, key=lambda record: int(record.get("idx", 0)))
    tmp_path = results_path.with_suffix(results_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as output_file:
        for record in sorted_records:
            output_file.write(
                json.dumps(record, ensure_ascii=False, default=str) + "\n"
            )
    tmp_path.replace(results_path)


def summarize(
    records: list[dict[str, Any]],
    total_requested: int | None = None,
) -> dict[str, Any]:
    total = len(records)
    errors = sum(1 for record in records if record.get("error"))
    exact = sum(1 for record in records if record.get("exact_match"))
    judge_errors = sum(
        1 for record in records if record.get("judge_confidence") == "error"
    )
    judge_total = sum(
        1
        for record in records
        if "correct_llm" in record and record.get("judge_confidence") != "error"
    )
    judge_correct = sum(1 for record in records if record.get("correct_llm"))
    avg_f1 = (
        sum(float(record.get("f1", 0.0)) for record in records) / total
        if total
        else 0.0
    )
    return {
        "total_requested": total if total_requested is None else total_requested,
        "completed": total,
        "total": total,
        "errors": errors,
        "exact_match": exact / total if total else 0.0,
        "correct": exact,
        "average_f1": avg_f1,
        "judge_errors": judge_errors,
        "judge_total": judge_total,
        "judge_correct": judge_correct,
        "judge_accuracy": judge_correct / judge_total if judge_total else 0.0,
    }


if __name__ == "__main__":
    main()
