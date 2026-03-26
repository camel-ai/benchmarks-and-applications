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
import os
import json
import time
import argparse
import threading

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv
from typing import Any, Dict, List, Tuple
from datasets import load_dataset

from camel.tasks import Task
from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType
from camel.societies.workforce.workforce import Workforce, WorkforceMode

from .clients import RetrieverClient
from .fusion import fuse_rrf, rerank_light
from .prompts import (
    ANSWER_OPEN_SYSTEM,
    ANSWER_SYSTEM,
    JUDGE_SYSTEM,
    REWRITE_SYSTEM,
    AnswerOutput,
    JudgeOutput,
    RewriteOutput,
    build_answer_user,
    build_answer_user_open,
    build_judge_user,
    build_rewrite_user,
)
from .utils import em_max_over_ground_truths, parse_possible_answers


_THREAD_STATE = threading.local()


def make_model(args, max_tokens: int):
    return ModelFactory.create(
        model_platform=ModelPlatformType.VLLM,
        model_type=args.model_path,
        model_config_dict={
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": int(max_tokens),
        },
        api_key=args.llm_api_key,
        url=args.llm_base_url,
        timeout=args.llm_timeout,
        max_retries=args.llm_max_retries,
    )


def make_agent(args, system_text: str, max_tokens: int) -> ChatAgent:
    return ChatAgent(
        system_message=system_text,
        model=make_model(args, max_tokens),
        message_window_size=1,
    )


def dedup_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        value = str(item).strip()
        if value and value not in seen:
            out.append(value)
            seen.add(value)
    return out


def _extract_json_object(text: str) -> str:
    value = (text or "").strip()
    if not value:
        return ""

    if "```" in value:
        parts = value.split("```")
        for chunk in parts:
            chunk = chunk.strip()
            if not chunk:
                continue
            if chunk.startswith("json"):
                chunk = chunk[4:].strip()
            if chunk.startswith("{") and chunk.endswith("}"):
                return chunk

    start = value.find("{")
    if start == -1:
        return ""

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(value)):
        ch = value[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return value[start : idx + 1]
    return ""


def _task_result_content(text: str) -> str:
    value = (text or "").strip()
    if not value:
        return ""

    obj_text = _extract_json_object(value)
    candidates = [value]
    if obj_text and obj_text != value:
        candidates.insert(0, obj_text)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict):
            content = parsed.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return value


def parse_model_json(model_cls, text: str):
    value = (text or "").strip()
    if not value:
        return None

    normalized = _task_result_content(value)
    candidates = [normalized, _extract_json_object(normalized)]
    if model_cls.__name__ == "RewriteOutput" and normalized:
        if normalized.lower() == "task processing failed":
            candidates.append(
                json.dumps(
                    {"queries": [], "entities": []},
                    ensure_ascii=False,
                )
            )
    elif model_cls.__name__ == "AnswerOutput" and normalized:
        if normalized.lower() == "task processing failed":
            candidates.append(json.dumps({"answer": "unknown"}, ensure_ascii=False))
        candidates.append(json.dumps({"answer": normalized}, ensure_ascii=False))
    elif model_cls.__name__ == "JudgeOutput" and normalized:
        if normalized.lower() == "task processing failed":
            candidates.append(
                json.dumps(
                    {
                        "support_level": "No support",
                        "web_search_query": "",
                        "missing_entities": [],
                    },
                    ensure_ascii=False,
                )
            )

    for candidate in candidates:
        if not candidate:
            continue
        try:
            return model_cls.model_validate_json(candidate)
        except Exception:
            continue
    return None


def task_text(task: Task) -> str:
    return (getattr(task, "result", None) or "").strip()


def _message_like_content(message: Any) -> str:
    if message is None:
        return ""
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        if parts:
            return "\n".join(parts).strip()
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text.strip()
    return str(message).strip()


def agent_text(response: Any) -> str:
    if response is None:
        return ""
    for attr in ("msg", "message"):
        value = getattr(response, attr, None)
        text = _message_like_content(value)
        if text:
            return text
    for attr in ("msgs", "messages"):
        values = getattr(response, attr, None)
        if isinstance(values, list) and values:
            for value in reversed(values):
                text = _message_like_content(value)
                if text:
                    return text
    text = getattr(response, "content", None)
    if isinstance(text, str):
        return text.strip()
    return str(response).strip()


def step_parse(agent: ChatAgent, model_cls, prompt: str):
    try:
        response = agent.step(prompt)
    except Exception:
        return None
    return parse_model_json(model_cls, agent_text(response))


def judge_once(judge_agent: ChatAgent, prompt: str):
    return step_parse(judge_agent, JudgeOutput, prompt)


def get_thread_resources(
    args,
) -> Tuple[Workforce, RetrieverClient, ChatAgent, ChatAgent]:
    workforce = getattr(_THREAD_STATE, "workforce", None)
    retriever = getattr(_THREAD_STATE, "retriever", None)
    judge_agent = getattr(_THREAD_STATE, "judge_agent", None)
    open_answer_agent = getattr(_THREAD_STATE, "open_answer_agent", None)

    if workforce is None:
        workforce = build_workforce(args)
        _THREAD_STATE.workforce = workforce

    if retriever is None:
        retriever = RetrieverClient(args.retrieval_url, timeout=args.retr_timeout)
        _THREAD_STATE.retriever = retriever

    if judge_agent is None:
        judge_agent = make_agent(args, JUDGE_SYSTEM, args.judge_max_tokens)
        _THREAD_STATE.judge_agent = judge_agent

    if open_answer_agent is None:
        open_answer_agent = make_agent(args, ANSWER_OPEN_SYSTEM, args.max_new_tokens)
        _THREAD_STATE.open_answer_agent = open_answer_agent

    return workforce, retriever, judge_agent, open_answer_agent


def process_sample(
    item_id: int,
    question: str,
    gold_answers: List[str],
    args,
) -> Dict[str, Any]:
    workforce, retriever, judge_agent, open_answer_agent = get_thread_resources(args)
    pred, queries, entities, supported = run_one(
        workforce, retriever, judge_agent, open_answer_agent, question, args
    )
    em = em_max_over_ground_truths(pred, gold_answers)
    return {
        "id": item_id,
        "question": question,
        "pred": pred,
        "em": em,
        "gold": gold_answers,
        "queries": queries,
        "entities": entities,
        "judge_supported": bool(supported),
    }


def build_workforce(args) -> Workforce:
    workforce = Workforce(
        description="PopQA Agentic RAG Pipeline",
        mode=WorkforceMode.PIPELINE,
        coordinator_agent=make_agent(args, "You are the coordinator.", 512),
        task_agent=make_agent(args, "You are the task handler.", 512),
        graceful_shutdown_timeout=0.0,
        use_structured_output_handler=False,
        failure_handling_config={
            "enabled_strategies": ["retry"],
            "max_retry_attempts": 1,
            "halt_on_max_retries": False,
        },
    )
    workforce.add_single_agent_worker(
        description="Rewrite PopQA questions into high-recall search queries and return strict JSON with queries and entities.",
        worker=make_agent(args, REWRITE_SYSTEM, args.rewrite_max_tokens),
        pool_max_size=args.concurrency,
    )
    workforce.add_single_agent_worker(
        description="Answer using only passages and return strict JSON with a single answer field.",
        worker=make_agent(args, ANSWER_SYSTEM, args.max_new_tokens),
        pool_max_size=args.concurrency,
    )
    return workforce


def run_one(
    workforce: Workforce,
    retriever: RetrieverClient,
    judge_agent: ChatAgent,
    open_answer_agent: ChatAgent,
    question: str,
    args,
) -> Tuple[str, List[str], List[str], bool]:
    workforce.reset()
    rewrite_task = Task(content=build_rewrite_user(question, args.num_queries))
    workforce.pipeline_add(rewrite_task).pipeline_build()
    rewrite_obj = parse_model_json(
        RewriteOutput, task_text(workforce.process_task(rewrite_task))
    )

    rewritten = dedup_keep_order(list(getattr(rewrite_obj, "queries", []) or []))
    entities = dedup_keep_order(list(getattr(rewrite_obj, "entities", []) or []))[:5]
    queries = dedup_keep_order([question] + rewritten)[: max(1, args.num_queries)]

    doc_lists = retriever.call_batch(queries, topk=args.retr_topk_per_query)
    fused = fuse_rrf(doc_lists, rrf_k=args.rrf_k)
    ctx_docs = rerank_light(question, fused, topn=args.fused_topn, out_k=args.ctx_topk)

    answer_prompt = build_answer_user(
        question, ctx_docs, max_passage_chars=args.max_passage_chars
    )
    workforce.reset()
    answer_task = Task(content=answer_prompt)
    answer_task.set_id("answer_task")
    workforce.pipeline_add(answer_task).pipeline_build()
    answer_text = task_text(workforce.process_task(answer_task))
    answer_obj = parse_model_json(AnswerOutput, answer_text)
    pred = (getattr(answer_obj, "answer", "") or "").strip() if answer_obj else ""
    if not pred:
        pred = answer_text.strip()

    judge_obj = judge_once(
        judge_agent,
        build_judge_user(
            question, pred, ctx_docs, max_passage_chars=args.max_passage_chars
        ),
    )
    support_level = (
        (getattr(judge_obj, "support_level", "") or "").strip() if judge_obj else ""
    )
    supported = support_level == "Fully supported"
    judge_query = (
        (getattr(judge_obj, "web_search_query", "") or "").strip() if judge_obj else ""
    )
    judge_missing = (
        list(getattr(judge_obj, "missing_entities", []) or []) if judge_obj else []
    )

    final_pred = pred or "unknown"
    final_supported = supported

    should_retry = args.enable_retry and (
        (not supported) or (final_pred.strip().lower() == "unknown")
    )
    if should_retry:
        retry_queries = dedup_keep_order(
            queries
            + entities
            + judge_missing
            + [judge_query, f"{question} {final_pred}", final_pred]
        )[: max(1, args.retry_num_queries)]
        retry_lists = retriever.call_batch(
            retry_queries, topk=args.retry_retr_topk_per_query
        )
        retry_fused = fuse_rrf(retry_lists, rrf_k=args.rrf_k)
        retry_ctx = rerank_light(
            question, retry_fused, topn=args.fused_topn, out_k=args.ctx_topk
        )

        if final_pred.strip().lower() == "unknown":
            answer_obj_2 = step_parse(
                open_answer_agent, AnswerOutput, build_answer_user_open(question)
            )
            pred_2 = (
                (getattr(answer_obj_2, "answer", "") or "").strip()
                if answer_obj_2
                else ""
            )
        else:
            answer_prompt_2 = build_answer_user(
                question, retry_ctx, max_passage_chars=args.max_passage_chars
            )
            workforce.reset()
            answer_task_2 = Task(content=answer_prompt_2)
            answer_task_2.set_id("answer_task_2")
            workforce.pipeline_add(answer_task_2).pipeline_build()
            answer_text_2 = task_text(workforce.process_task(answer_task_2))
            answer_obj_2 = parse_model_json(AnswerOutput, answer_text_2)
            pred_2 = (
                (getattr(answer_obj_2, "answer", "") or "").strip()
                if answer_obj_2
                else ""
            )
            if not pred_2:
                pred_2 = answer_text_2.strip()

        judge_obj_2 = judge_once(
            judge_agent,
            build_judge_user(
                question,
                pred_2,
                retry_ctx,
                max_passage_chars=args.max_passage_chars,
            ),
        )
        support_level_2 = (
            (getattr(judge_obj_2, "support_level", "") or "").strip()
            if judge_obj_2
            else ""
        )
        supported_2 = support_level_2 == "Fully supported"

        if supported_2:
            final_pred = pred_2 or final_pred
            final_supported = True
        else:
            final_supported = False
            if args.force_unknown_if_unsupported:
                final_pred = "unknown"

    return final_pred, queries, entities, final_supported


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default=os.getenv("MODEL_PATH"),
        required=os.getenv("MODEL_PATH") is None,
    )
    parser.add_argument(
        "--llm-base-url", default=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8001/v1")
    )
    parser.add_argument("--llm-api-key", default=os.getenv("LLM_API_KEY", "EMPTY"))
    parser.add_argument(
        "--llm-timeout", type=float, default=float(os.getenv("LLM_TIMEOUT", "120"))
    )
    parser.add_argument(
        "--llm-max-retries", type=int, default=int(os.getenv("LLM_MAX_RETRIES", "2"))
    )
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--sample-concurrency", type=int, default=4)
    parser.add_argument(
        "--retrieval-url",
        default=os.getenv("RETRIEVAL_URL", "http://127.0.0.1:8000/retrieve"),
    )
    parser.add_argument(
        "--retr-timeout", type=int, default=int(os.getenv("RETR_TIMEOUT", "120"))
    )
    parser.add_argument("--num-queries", type=int, default=3)
    parser.add_argument("--retr-topk-per-query", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--fused-topn", type=int, default=50)
    parser.add_argument("--ctx-topk", type=int, default=8)
    parser.add_argument("--max-passage-chars", type=int, default=900)
    parser.add_argument("--enable-retry", action="store_true")
    parser.add_argument("--retry-num-queries", type=int, default=4)
    parser.add_argument("--retry-retr-topk-per-query", type=int, default=5)
    parser.add_argument("--force-unknown-if-unsupported", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--rewrite-max-tokens", type=int, default=128)
    parser.add_argument("--judge-max-tokens", type=int, default=192)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--out", default="outputs/popqa_workforce_pipeline_preds.jsonl")
    return parser


def main() -> None:
    load_dotenv()
    parser = build_arg_parser()
    args = parser.parse_args()

    dataset = load_dataset("akariasai/PopQA", split="test")
    if args.max_samples and args.max_samples > 0:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    em_total = 0
    n = 0
    start_time = time.time()

    sample_workers = max(1, int(args.sample_concurrency))

    with out_path.open("w", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=sample_workers) as executor:
            for start in tqdm(range(0, len(dataset), args.batch_size)):
                batch = dataset.select(
                    range(start, min(start + args.batch_size, len(dataset)))
                )
                questions = [ex["question"] for ex in batch]
                golds = [parse_possible_answers(ex["possible_answers"]) for ex in batch]
                ids = [int(ex["id"]) for ex in batch]

                futures = [
                    executor.submit(
                        process_sample, item_id, question, gold_answers, args
                    )
                    for item_id, question, gold_answers in zip(ids, questions, golds)
                ]

                rows: List[Dict[str, Any]] = []
                for future in as_completed(futures):
                    rows.append(future.result())

                rows.sort(key=lambda row: row["id"])
                for row in rows:
                    em_total += int(row["em"])
                    n += 1
                    f_out.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_time = time.time() - start_time
    em = em_total / max(n, 1)
    qps = n / total_time if total_time > 0 else 0.0
    print(f"EM = {em:.4f} ({em_total}/{n})")
    print(f"Total time: {total_time:.1f}s | QPS: {qps:.2f} samples/s")


if __name__ == "__main__":
    main()
