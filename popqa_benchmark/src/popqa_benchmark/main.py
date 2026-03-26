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

from tqdm import tqdm
from pathlib import Path
from dotenv import load_dotenv
from typing import List, Tuple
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


def dedup_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        value = str(item).strip()
        if value and value not in seen:
            out.append(value)
            seen.add(value)
    return out


def parse_model_json(model_cls, text: str):
    value = (text or "").strip()
    if not value:
        return None
    try:
        return model_cls.model_validate_json(value)
    except Exception:
        return None


def task_text(task: Task) -> str:
    return (getattr(task, "result", None) or "").strip()


def build_workforce(args) -> Workforce:
    def make_model(max_tokens: int):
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

    def make_agent(system_text: str, max_tokens: int) -> ChatAgent:
        return ChatAgent(
            system_message=system_text,
            model=make_model(max_tokens),
            message_window_size=1,
        )

    workforce = Workforce(
        description="PopQA Agentic RAG Pipeline",
        mode=WorkforceMode.PIPELINE,
        coordinator_agent=make_agent("You are the coordinator.", 512),
        task_agent=make_agent("You are the task handler.", 512),
    )
    workforce.add_single_agent_worker(
        description="Rewrite PopQA questions into high-recall search queries.",
        worker=make_agent(REWRITE_SYSTEM, args.rewrite_max_tokens),
        pool_max_size=args.concurrency,
    )
    workforce.add_single_agent_worker(
        description="Answer with the shortest exact-match-oriented string using only passages.",
        worker=make_agent(ANSWER_SYSTEM, args.max_new_tokens),
        pool_max_size=args.concurrency,
    )
    workforce.add_single_agent_worker(
        description="Judge whether the answer is directly supported by at least one passage.",
        worker=make_agent(JUDGE_SYSTEM, args.judge_max_tokens),
        pool_max_size=args.concurrency,
    )
    return workforce


def run_one(
    workforce: Workforce,
    retriever: RetrieverClient,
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

    workforce.reset()
    answer_task = Task(
        content=build_answer_user(
            question, ctx_docs, max_passage_chars=args.max_passage_chars
        )
    )
    answer_task.set_id("answer_task")
    judge_task = Task(content="")
    judge_task.set_id("judge_task")
    workforce.pipeline_add(answer_task).pipeline_add(
        judge_task, dependencies=["answer_task"]
    ).pipeline_build()

    answer_obj = parse_model_json(
        AnswerOutput, task_text(workforce.process_task(answer_task))
    )
    pred = (getattr(answer_obj, "answer", "") or "").strip() if answer_obj else ""
    judge_task.content = build_judge_user(
        question, pred, ctx_docs, max_passage_chars=args.max_passage_chars
    )
    judge_obj = parse_model_json(
        JudgeOutput, task_text(workforce.process_task(judge_task))
    )
    supported = bool(getattr(judge_obj, "supported", False)) if judge_obj else False

    final_pred = pred or "unknown"
    final_supported = supported

    if args.enable_retry and not supported:
        retry_queries = dedup_keep_order(
            queries + entities + [f"{question} {final_pred}", final_pred]
        )[: max(1, args.retry_num_queries)]
        retry_lists = retriever.call_batch(
            retry_queries, topk=args.retry_retr_topk_per_query
        )
        retry_fused = fuse_rrf(retry_lists, rrf_k=args.rrf_k)
        retry_ctx = rerank_light(
            question, retry_fused, topn=args.fused_topn, out_k=args.ctx_topk
        )

        workforce.reset()
        answer_task_2 = Task(
            content=build_answer_user(
                question, retry_ctx, max_passage_chars=args.max_passage_chars
            )
        )
        answer_task_2.set_id("answer_task_2")
        judge_task_2 = Task(content="")
        judge_task_2.set_id("judge_task_2")
        workforce.pipeline_add(answer_task_2).pipeline_add(
            judge_task_2, dependencies=["answer_task_2"]
        ).pipeline_build()

        answer_obj_2 = parse_model_json(
            AnswerOutput, task_text(workforce.process_task(answer_task_2))
        )
        pred_2 = (
            (getattr(answer_obj_2, "answer", "") or "").strip() if answer_obj_2 else ""
        )
        judge_task_2.content = build_judge_user(
            question,
            pred_2,
            retry_ctx,
            max_passage_chars=args.max_passage_chars,
        )
        judge_obj_2 = parse_model_json(
            JudgeOutput, task_text(workforce.process_task(judge_task_2))
        )
        supported_2 = (
            bool(getattr(judge_obj_2, "supported", False)) if judge_obj_2 else False
        )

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

    retriever = RetrieverClient(args.retrieval_url, timeout=args.retr_timeout)
    workforce = build_workforce(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    em_total = 0
    n = 0
    start_time = time.time()

    with out_path.open("w", encoding="utf-8") as f_out:
        for start in tqdm(range(0, len(dataset), args.batch_size)):
            batch = dataset.select(
                range(start, min(start + args.batch_size, len(dataset)))
            )
            questions = [ex["question"] for ex in batch]
            golds = [parse_possible_answers(ex["possible_answers"]) for ex in batch]
            ids = [int(ex["id"]) for ex in batch]

            for item_id, question, gold_answers in zip(ids, questions, golds):
                pred, queries, entities, supported = run_one(
                    workforce, retriever, question, args
                )
                em = em_max_over_ground_truths(pred, gold_answers)
                em_total += em
                n += 1
                row = {
                    "id": item_id,
                    "question": question,
                    "pred": pred,
                    "em": em,
                    "gold": gold_answers,
                    "queries": queries,
                    "entities": entities,
                    "judge_supported": bool(supported),
                }
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_time = time.time() - start_time
    em = em_total / max(n, 1)
    qps = n / total_time if total_time > 0 else 0.0
    print(f"EM = {em:.4f} ({em_total}/{n})")
    print(f"Total time: {total_time:.1f}s | QPS: {qps:.2f} samples/s")


if __name__ == "__main__":
    main()
