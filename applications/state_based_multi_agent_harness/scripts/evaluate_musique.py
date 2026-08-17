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
"""Evaluate the single- or multi-agent CAMEL harness on MuSiQue dev."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from camel.toolkits import FunctionTool

from camel_harness.harness.multi import run_multi
from camel_harness.harness.single import run_single
from camel_harness.harness.tool import run_tool
from camel_harness.tool.search import configure_search, search_engine
from scripts.evaluate_hotpotqa import (
    create_local_model,
    exact_match,
    extract_answer,
    f1_score,
    install_camel_warning_filter,
    judge_answer,
    make_model_config,
    write_results,
    write_summary,
)

DEFAULT_DATASET_PATH = Path("data/musique/musique_ans_v1.0_dev.jsonl")
DEFAULT_INDEX_DIR = Path("data/musique/faiss_musique")
DEFAULT_COLLECTION_NAME = "musique_articles"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"

MUSIQUE_SINGLE_SYSTEM_MESSAGE = """You are a focused MuSiQue research agent.
Use the local search tool to resolve relation chains. Do not repeat equivalent
searches. After at most six distinct searches, return the best-supported answer
in the exact format requested by the user."""

MUSIQUE_MULTI_SYSTEM_MESSAGE = """You are a MuSiQue workflow orchestrator.
You can only use the abstract plan, execute, and answer tools. Create one
relation-chain plan, delegate distinct focused subtasks, and do not repeat a
subtask. Call the answer tool after at most four execute calls, using the best
evidence the workers found."""

MUSIQUE_RESEARCH_PROMPT = """Answer the following multi-hop question using
the local search tool. Break the question into its component facts, search for
each fact, and use the intermediate answers to form focused follow-up searches.
Base the answer on the search results.

MuSiQue questions express relation chains compactly. Preserve capitalization:
a capitalized phrase can be the title of a work or a named entity. For example,
"the TITLE performer" can mean the performer of a work titled "TITLE", rather
than a performer whose name contains that word. Test that interpretation with
a focused search before trying broad alternatives.

Question:
{question}

After the final tool response, return ONLY a JSON object on a single line
(no markdown or code fences), exactly with these keys:
- justification: string (1-2 short sentences)
- answer: string (the final answer span only)

Do not include any extra keys or text before or after the JSON object.

Example (format only):
{{"justification":"The facts connect the entities.","answer":"Example entity"}}"""

MUSIQUE_MULTI_PROMPT = """Solve this compositional MuSiQue question using the
plan, execute, and answer workflow. Decompose it into a relation chain and give
each worker a focused search subtask. Preserve capitalization: a capitalized
phrase can be the title of a work or a named entity. For example, "the TITLE
performer" pattern can refer to the performer of a work with that title,
rather than a performer whose name contains that word. Once the retrieved
facts resolve the chain, call the answer tool instead of continuing to search.

Question: {question}"""

MUSIQUE_WORKER_SYSTEM_MESSAGE = """You are a focused MuSiQue search agent.
Resolve the assigned subtask using the local search tool. Use concise searches,
including follow-up searches based on intermediate entities. Return concise,
source-grounded findings to the orchestrator. If the retrieved evidence does
not answer the subtask, state what remains unknown."""


def main() -> None:
    args = parse_args()
    install_camel_warning_filter()
    args.output.mkdir(parents=True, exist_ok=True)
    write_command(args.output / "command.txt")

    examples = load_examples(
        path=args.dataset_path,
        limit=args.limit,
        offset=args.offset,
    )
    results_path = args.output / "results.jsonl"
    summary_path = args.output / "summary.json"

    configure_search(
        db_path=str(args.index_dir),
        sglang_url=args.embedding_url,
        sglang_model=args.embedding_model,
        collection=args.collection_name,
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

    def run_worker(example: dict[str, Any]) -> dict[str, Any]:
        model, judge_model = get_worker_models()
        return evaluate_example(
            idx=example["_idx"],
            example=example,
            mode=args.mode,
            model=model,
            model_url=args.model_url,
            judge_model=judge_model,
            judge_model_url=args.judge_model_url or args.model_url,
            max_iteration=args.max_iteration,
            worker_max_iteration=args.worker_max_iteration,
        )

    records: list[dict[str, Any]] = []
    write_results(results_path, records)
    with ThreadPoolExecutor(max_workers=max(1, args.n_workers)) as executor:
        future_to_example = {
            executor.submit(run_worker, example): example for example in examples
        }
        for completed, future in enumerate(as_completed(future_to_example), start=1):
            example = future_to_example[future]
            try:
                record = future.result()
            except Exception as exc:
                record = error_record(example=example, exc=exc, mode=args.mode)

            records.append(record)
            write_results(results_path, records)
            write_summary(summary_path, records, total_requested=len(examples))
            print(
                f"[{completed}/{len(examples)}] "
                f"em={int(record.get('exact_match', False))} "
                f"f1={record.get('f1', 0.0):.3f} "
                f"judge={record.get('correct_llm')} "
                f"id={record.get('id')}"
            )

    summary = write_summary(
        summary_path,
        records,
        total_requested=len(examples),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=4))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--embedding-url", default="http://localhost:30001")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--model-url", default="http://localhost:32001/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--mode", choices=("single", "multi", "tool"), default="single")
    parser.add_argument(
        "--limit", type=int, default=1, help="Number of questions to evaluate."
    )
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
    parser.add_argument(
        "--worker-max-iteration",
        type=int,
        default=None,
        help="Multi-mode worker iteration limit; defaults to --max-iteration.",
    )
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
        default=Path("local/evaluation/musique_smoke"),
        help="Output directory for command.txt, results.jsonl, and summary.json.",
    )
    args = parser.parse_args()

    if args.offset < 0:
        parser.error("--offset must be >= 0")
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if args.max_iteration <= 0:
        parser.error("--max-iteration must be > 0")
    if args.worker_max_iteration is None:
        args.worker_max_iteration = args.max_iteration
    if args.worker_max_iteration <= 0:
        parser.error("--worker-max-iteration must be > 0")
    return args


def write_command(command_path: Path) -> None:
    command = " ".join(shlex.quote(part) for part in [sys.executable, *sys.argv])
    command_path.write_text(command + "\n", encoding="utf-8")


def load_examples(
    path: str | Path,
    limit: int,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Load a stable slice of MuSiQue's JSONL dev split."""
    examples: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as dataset_file:
        for idx, line in enumerate(dataset_file):
            if idx < offset:
                continue
            if len(examples) >= limit:
                break
            if not line.strip():
                continue
            example = json.loads(line)
            examples.append({**example, "_idx": idx})
    return examples


def accepted_answers(example: dict[str, Any]) -> list[str]:
    """Return the primary answer and non-duplicate aliases."""
    answers: list[str] = []
    for answer in [example["answer"], *example.get("answer_aliases", [])]:
        answer = str(answer).strip()
        if answer and answer not in answers:
            answers.append(answer)
    return answers


def evaluate_example(
    idx: int,
    example: dict[str, Any],
    mode: str,
    model: Any,
    model_url: str,
    judge_model: Any,
    judge_model_url: str,
    max_iteration: int,
    worker_max_iteration: int | None = None,
) -> dict[str, Any]:
    """Run and immediately score one MuSiQue example."""
    question = example["question"]
    gold_answers = accepted_answers(example)
    agent_input = (
        MUSIQUE_MULTI_PROMPT.format(question=question)
        if mode == "multi"
        else (
            question
            if mode == "tool"
            else MUSIQUE_RESEARCH_PROMPT.format(question=question)
        )
    )
    tools = [FunctionTool(search_engine)]

    try:
        if mode == "multi":
            result = run_multi(
                task=agent_input,
                main_model=model,
                worker_model=model,
                model_url=model_url,
                system_message=MUSIQUE_MULTI_SYSTEM_MESSAGE,
                task_tools=tools,
                max_iteration=max_iteration,
                worker_max_iteration=worker_max_iteration or max_iteration,
                worker_system_message=MUSIQUE_WORKER_SYSTEM_MESSAGE,
            )
        elif mode == "tool":
            result = run_tool(
                task=agent_input,
                main_model=model,
                worker_model=model,
                model_url=model_url,
                task_tools=tools,
                max_rounds=max_iteration,
                worker_max_iteration=worker_max_iteration or max_iteration,
                worker_system_message=MUSIQUE_WORKER_SYSTEM_MESSAGE,
            )
        else:
            result = run_single(
                task=agent_input,
                model=model,
                model_url=model_url,
                system_message=MUSIQUE_SINGLE_SYSTEM_MESSAGE,
                tools=tools,
                max_iteration=max_iteration,
            )

        pred_raw = result["final_answer"]
        prediction = extract_answer(pred_raw) or pred_raw.strip()
        judge = judge_answer(
            question=question,
            gold_answer=json.dumps(gold_answers, ensure_ascii=False),
            prediction=prediction,
            judge_model=judge_model,
            judge_model_url=judge_model_url,
        )
        return {
            "idx": idx,
            "id": example["id"],
            "question": question,
            "gold_answer": example["answer"],
            "answer_aliases": example.get("answer_aliases", []),
            "num_hops": len(example.get("question_decomposition", [])),
            "prediction": prediction,
            "pred_raw": pred_raw,
            "agent_input": agent_input,
            "exact_match": any(
                exact_match(prediction, answer) for answer in gold_answers
            ),
            "f1": max(f1_score(prediction, answer) for answer in gold_answers),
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
            "id": example.get("id"),
            "question": question,
            "gold_answer": example.get("answer", ""),
            "answer_aliases": example.get("answer_aliases", []),
            "num_hops": len(example.get("question_decomposition", [])),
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
    example: dict[str, Any],
    exc: BaseException,
    mode: str,
) -> dict[str, Any]:
    question = example.get("question", "")
    agent_input = (
        MUSIQUE_MULTI_PROMPT.format(question=question)
        if mode == "multi"
        else (
            question
            if mode == "tool"
            else MUSIQUE_RESEARCH_PROMPT.format(question=question)
        )
    )
    return {
        "idx": example.get("_idx", 0),
        "id": example.get("id"),
        "question": question,
        "gold_answer": example.get("answer", ""),
        "answer_aliases": example.get("answer_aliases", []),
        "num_hops": len(example.get("question_decomposition", [])),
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
        "messages": [],
        "subagent_messages": [],
        "multi_agent_trace": [],
        "tool_history": [],
        "state_sequence": [],
        "rounds": None,
    }


if __name__ == "__main__":
    main()
