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
import re
import time
import argparse
import threading

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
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
    ANSWER_SYSTEM,
    JUDGE_SYSTEM,
    REWRITE_SYSTEM,
    AnswerOutput,
    JudgeOutput,
    RewriteOutput,
    build_answer_user,
    build_judge_user,
    build_rewrite_user,
)
from .utils import em_max_over_ground_truths, parse_possible_answers


_THREAD_STATE = threading.local()

_TASK_HEADER_RE = re.compile(
    r"^\s*---\s*Task\s+[^\n]+\s+Result\s*---\s*",
    flags=re.IGNORECASE,
)
_TASK_INLINE_RE = re.compile(
    r"^\s*Task\s+[^\n]+\s+Result\s*[:\-]?\s*",
    flags=re.IGNORECASE,
)
_RESPONSE_PREFIX_RE = re.compile(r"^\s*Response\s*:\s*", flags=re.IGNORECASE)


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


def strip_workforce_wrappers(text: str) -> str:
    value = (text or "").strip()
    if not value:
        return ""
    value = _TASK_HEADER_RE.sub("", value)
    value = _TASK_INLINE_RE.sub("", value)
    value = _RESPONSE_PREFIX_RE.sub("", value)
    return value.strip()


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
            if chunk.startswith("[") and chunk.endswith("]"):
                return chunk

    start = -1
    opener = ""
    for i, ch in enumerate(value):
        if ch in "{[":
            start = i
            opener = ch
            break
    if start == -1:
        return ""

    closer = "}" if opener == "{" else "]"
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
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return value[start : idx + 1]
    return ""


def _task_result_content(text: str) -> str:
    value = strip_workforce_wrappers(text)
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
                return strip_workforce_wrappers(content)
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
                json.dumps({"queries": [], "entities": []}, ensure_ascii=False)
            )

    elif model_cls.__name__ == "AnswerOutput" and normalized:
        if normalized.lower() == "task processing failed":
            candidates.append(json.dumps({"answer": "unknown"}, ensure_ascii=False))
        candidates.append(
            json.dumps(
                {"answer": strip_workforce_wrappers(normalized)}, ensure_ascii=False
            )
        )

    elif model_cls.__name__ == "JudgeOutput" and normalized:
        if normalized.lower() == "task processing failed":
            candidates.append(
                json.dumps(
                    {
                        "supported": False,
                        "passage_id": None,
                        "quote": "",
                        "canonical_answer": "",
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
    return strip_workforce_wrappers((getattr(task, "result", None) or "").strip())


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


def judge_once(judge_agent: ChatAgent, prompt: str):
    try:
        response = judge_agent.step(prompt)
    except Exception:
        return None
    return parse_model_json(JudgeOutput, strip_workforce_wrappers(agent_text(response)))


def _fallback_parse_rewrite(question: str, text: str, limit: int) -> List[str]:
    value = strip_workforce_wrappers(text)
    if not value:
        return [question.strip()]

    json_block = _extract_json_object(value)
    if json_block:
        try:
            obj = json.loads(json_block)
            if isinstance(obj, dict):
                queries = obj.get("queries", []) or []
                cleaned = [str(x).strip() for x in queries if str(x).strip()]
                return dedup_keep_order([question.strip()] + cleaned)[: max(1, limit)]
            if isinstance(obj, list):
                cleaned = [str(x).strip() for x in obj if str(x).strip()]
                return dedup_keep_order([question.strip()] + cleaned)[: max(1, limit)]
        except Exception:
            pass

    lines = [ln.strip(" -?\t\r") for ln in value.splitlines()]
    lines = [ln for ln in lines if ln]

    cleaned: List[str] = []
    for line in lines:
        if line.startswith("{") or line.startswith("["):
            continue
        if "rewrite_task" in line.lower() or "answer_task" in line.lower():
            continue
        if line.lower().startswith(("queries", "entities")):
            line = re.sub(
                r"^(queries|query|entities|entity)\s*:\s*", "", line, flags=re.I
            ).strip()
        if line:
            cleaned.append(line)

    return dedup_keep_order([question.strip()] + cleaned)[: max(1, limit)]


def sanitize_queries(question: str, rewritten: List[str], limit: int) -> List[str]:
    cleaned: List[str] = []
    for q in rewritten:
        value = strip_workforce_wrappers(q)
        if not value:
            continue
        if value.startswith("{") or value.startswith("["):
            continue
        if "rewrite_task" in value.lower() or "answer_task" in value.lower():
            continue
        cleaned.append(value)
    return dedup_keep_order([question] + cleaned)[: max(1, limit)]


def sanitize_answer(text: str) -> str:
    value = strip_workforce_wrappers(text)
    return value or "unknown"


def get_thread_resources(args) -> Tuple[Workforce, ChatAgent]:
    workforce = getattr(_THREAD_STATE, "workforce", None)
    judge_agent = getattr(_THREAD_STATE, "judge_agent", None)

    if workforce is None:
        workforce = build_workforce(args)
        _THREAD_STATE.workforce = workforce

    if judge_agent is None:
        judge_agent = make_agent(args, JUDGE_SYSTEM, args.judge_max_tokens)
        _THREAD_STATE.judge_agent = judge_agent

    return workforce, judge_agent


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


def run_rewrite_step(question: str, args) -> Tuple[List[str], List[str]]:
    workforce, _ = get_thread_resources(args)
    workforce.reset()
    rewrite_task = Task(content=build_rewrite_user(question, args.num_queries))
    rewrite_task.set_id("rewrite_task")
    workforce.pipeline_add(rewrite_task).pipeline_build()
    rewrite_text = task_text(workforce.process_task(rewrite_task))
    rewrite_obj = parse_model_json(RewriteOutput, rewrite_text)

    if rewrite_obj is not None:
        rewritten = dedup_keep_order(list(getattr(rewrite_obj, "queries", []) or []))
        entities = dedup_keep_order(list(getattr(rewrite_obj, "entities", []) or []))[
            :5
        ]
    else:
        rewritten = _fallback_parse_rewrite(question, rewrite_text, args.num_queries)
        entities = []

    queries = sanitize_queries(question, rewritten, args.num_queries)
    return queries, entities


def run_answer_step(question: str, ctx_docs: List[Dict[str, Any]], args) -> str:
    workforce, _ = get_thread_resources(args)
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
    return sanitize_answer(pred or answer_text.strip() or "unknown")


def run_judge_step(question: str, pred: str, ctx_docs: List[Dict[str, Any]], args):
    _, judge_agent = get_thread_resources(args)
    return judge_once(
        judge_agent,
        build_judge_user(
            question, pred, ctx_docs, max_passage_chars=args.max_passage_chars
        ),
    )


def build_ctx_docs_per_q(
    questions: List[str],
    queries_per_q: List[List[str]],
    retriever: RetrieverClient,
    topk: int,
    args,
) -> List[List[Dict[str, Any]]]:
    flat_queries: List[str] = []
    offsets: List[Tuple[int, int]] = []
    cur = 0
    for queries in queries_per_q:
        flat_queries.extend(queries)
        offsets.append((cur, cur + len(queries)))
        cur += len(queries)

    flat_doc_lists = retriever.call_batch(flat_queries, topk=topk)

    ctx_docs_per_q: List[List[Dict[str, Any]]] = []
    for question, (a, b) in zip(questions, offsets):
        fused = fuse_rrf(flat_doc_lists[a:b], rrf_k=args.rrf_k)
        ctx_docs = rerank_light(
            question, fused, topn=args.fused_topn, out_k=args.ctx_topk
        )
        ctx_docs_per_q.append(ctx_docs)
    return ctx_docs_per_q


def process_batch(
    ids: List[int],
    questions: List[str],
    golds: List[List[str]],
    retriever: RetrieverClient,
    args,
    executor: ThreadPoolExecutor,
) -> List[Dict[str, Any]]:
    rewrite_results = list(executor.map(lambda q: run_rewrite_step(q, args), questions))
    queries_per_q = [item[0] for item in rewrite_results]
    entities_per_q = [item[1] for item in rewrite_results]

    ctx_docs_per_q = build_ctx_docs_per_q(
        questions, queries_per_q, retriever, args.retr_topk_per_query, args
    )

    preds = list(
        executor.map(
            lambda pair: run_answer_step(pair[0], pair[1], args),
            zip(questions, ctx_docs_per_q),
        )
    )

    judge_objs = list(
        executor.map(
            lambda triple: run_judge_step(triple[0], triple[1], triple[2], args),
            zip(questions, preds, ctx_docs_per_q),
        )
    )

    final_preds = preds[:]
    supported = [False] * len(preds)
    for i, judge_obj in enumerate(judge_objs):
        ok = bool(getattr(judge_obj, "supported", False)) if judge_obj else False
        supported[i] = ok
        if ok:
            canonical_answer = sanitize_answer(
                (getattr(judge_obj, "canonical_answer", "") or "").strip()
            )
            quote = sanitize_answer((getattr(judge_obj, "quote", "") or "").strip())
            final_preds[i] = canonical_answer or quote or final_preds[i]

    if args.enable_retry:
        fail_idx = [i for i, ok in enumerate(supported) if not ok]
        if fail_idx:
            retry_queries_per_fail: List[List[str]] = []
            retry_questions: List[str] = []
            for i in fail_idx:
                retry_qs = dedup_keep_order(
                    queries_per_q[i]
                    + entities_per_q[i]
                    + [f"{questions[i]} {final_preds[i]}", final_preds[i]]
                )[: max(1, args.retry_num_queries)]
                retry_queries_per_fail.append(retry_qs)
                retry_questions.append(questions[i])

            retry_ctx_docs = build_ctx_docs_per_q(
                retry_questions,
                retry_queries_per_fail,
                retriever,
                args.retry_retr_topk_per_query,
                args,
            )

            retry_preds = list(
                executor.map(
                    lambda pair: run_answer_step(pair[0], pair[1], args),
                    zip(retry_questions, retry_ctx_docs),
                )
            )
            retry_judges = list(
                executor.map(
                    lambda triple: run_judge_step(
                        triple[0], triple[1], triple[2], args
                    ),
                    zip(retry_questions, retry_preds, retry_ctx_docs),
                )
            )

            for j, i in enumerate(fail_idx):
                judge_obj = retry_judges[j]
                ok = (
                    bool(getattr(judge_obj, "supported", False)) if judge_obj else False
                )
                if ok:
                    canonical_answer = sanitize_answer(
                        (getattr(judge_obj, "canonical_answer", "") or "").strip()
                    )
                    quote = sanitize_answer(
                        (getattr(judge_obj, "quote", "") or "").strip()
                    )
                    final_preds[i] = canonical_answer or quote or retry_preds[j]
                    supported[i] = True
                else:
                    supported[i] = False
                    if args.force_unknown_if_unsupported:
                        final_preds[i] = "unknown"
                    else:
                        final_preds[i] = sanitize_answer(
                            retry_preds[j] or final_preds[i]
                        )

    rows: List[Dict[str, Any]] = []
    for item_id, question, pred, gold, queries, entities, ok in zip(
        ids, questions, final_preds, golds, queries_per_q, entities_per_q, supported
    ):
        pred = sanitize_answer(pred)
        rows.append(
            {
                "id": item_id,
                "question": question,
                "pred": pred,
                "em": em_max_over_ground_truths(pred, gold),
                "gold": gold,
                "queries": queries,
                "entities": entities,
                "judge_supported": bool(ok),
            }
        )
    return rows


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
    retriever = RetrieverClient(args.retrieval_url, timeout=args.retr_timeout)

    em_total = 0
    n = 0
    start_time = time.time()

    worker_count = max(1, int(args.sample_concurrency))

    with out_path.open("w", encoding="utf-8") as f_out:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            for start in tqdm(range(0, len(dataset), args.batch_size)):
                batch = dataset.select(
                    range(start, min(start + args.batch_size, len(dataset)))
                )
                questions = [ex["question"] for ex in batch]
                golds = [parse_possible_answers(ex["possible_answers"]) for ex in batch]
                ids = [int(ex["id"]) for ex in batch]

                rows = process_batch(ids, questions, golds, retriever, args, executor)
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
