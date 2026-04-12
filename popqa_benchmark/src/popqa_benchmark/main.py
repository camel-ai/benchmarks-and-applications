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
import argparse
import json
import time
from typing import Any, Dict, List, Tuple

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from camel.agents import ChatAgent
from camel.societies.workforce import Workforce

try:
    from camel.societies.workforce.workforce import WorkforceMode
except Exception:
    WorkforceMode = None

from .clients import call_retriever_batch
from .fusion import fuse_rrf, rerank_light
from .prompts import (
    ANSWER_SYSTEM,
    FALLBACK_SYSTEM,
    JUDGE_SYSTEM,
    REWRITE_SYSTEM,
    build_answer_prompt,
    build_fallback_prompt,
    build_judge_prompt,
    build_rewrite_prompt,
    postprocess_answer,
    safe_parse_answer_output,
    safe_parse_judge_output,
    safe_parse_rewrite_output,
)
from .utils import em_max_over_ground_truths


def vllm_generate_full(
    llm: LLM,
    prompts: List[str],
    sampling: SamplingParams,
) -> List[str]:
    outs = llm.generate(prompts, sampling)
    texts = []
    for o in outs:
        if not o.outputs:
            texts.append("")
        else:
            texts.append((o.outputs[0].text or "").strip())
    return texts


class CamelWorkforceOrchestrator:
    def __init__(self):
        mode = WorkforceMode.PIPELINE if WorkforceMode is not None else None
        if mode is not None:
            self.workforce = Workforce(
                description="PopQA multi-stage agentic RAG workflow with fallback",
                mode=mode,
            )
        else:
            self.workforce = Workforce(
                description="PopQA multi-stage agentic RAG workflow with fallback",
            )

        self.query_analyst = ChatAgent(system_message=REWRITE_SYSTEM)
        self.retriever_agent = ChatAgent(
            system_message="You are responsible for retrieval orchestration and document handoff."
        )
        self.answer_writer = ChatAgent(system_message=ANSWER_SYSTEM)
        self.fallback_writer = ChatAgent(system_message=FALLBACK_SYSTEM)
        self.evidence_judge = ChatAgent(system_message=JUDGE_SYSTEM)

        self.workforce.add_single_agent_worker(
            description="Query analysis stage",
            worker=self.query_analyst,
        )
        self.workforce.add_single_agent_worker(
            description="Retrieval stage",
            worker=self.retriever_agent,
        )
        self.workforce.add_single_agent_worker(
            description="Answer generation stage",
            worker=self.answer_writer,
        )
        self.workforce.add_single_agent_worker(
            description="Fallback answer stage (parametric knowledge)",
            worker=self.fallback_writer,
        )
        self.workforce.add_single_agent_worker(
            description="Evidence verification stage",
            worker=self.evidence_judge,
        )

        self.trace: List[Dict[str, Any]] = []

    def run_stage(self, stage_name: str, fn, *args, **kwargs):
        t0 = time.time()
        out = fn(*args, **kwargs)
        self.trace.append({"stage": stage_name, "elapsed": time.time() - t0})
        return out

    def get_trace(self) -> List[Dict[str, Any]]:
        return self.trace[:]


def process_batch_with_camel_workforce(
    orchestrator: CamelWorkforceOrchestrator,
    questions: List[str],
    ids: List[int],
    golds: List[List[str]],
    llm: LLM,
    tokenizer,
    args,
    sampling_rewrite: SamplingParams,
    sampling_answer: SamplingParams,
    sampling_judge: SamplingParams,
):
    def to_prompt(system_msg: str, user_msg: str) -> str:
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        if "Qwen3" in args.model_path:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    rw_prompts = []
    for q in questions:
        sysm, usrm = build_rewrite_prompt(q, num_queries=args.num_queries)
        rw_prompts.append(to_prompt(sysm, usrm))

    rw_texts = orchestrator.run_stage(
        "rewrite_generation",
        vllm_generate_full,
        llm,
        rw_prompts,
        sampling_rewrite,
    )

    queries_per_q: List[List[str]] = []
    entities_per_q: List[List[str]] = []
    for q, outtxt in zip(questions, rw_texts):
        qs, ents = safe_parse_rewrite_output(outtxt)

        seen = set()
        qs2 = []
        for x in qs:
            x = x.strip()
            if x and x not in seen:
                qs2.append(x)
                seen.add(x)

        q0 = q.strip()
        if q0:
            if q0 in seen:
                qs2 = [q0] + [x for x in qs2 if x != q0]
            else:
                qs2.insert(0, q0)
                seen.add(q0)

        if not qs2:
            qs2 = [q0] if q0 else [q]

        seen2 = set()
        ents2 = []
        for e in ents:
            e = e.strip()
            if e and e not in seen2:
                ents2.append(e)
                seen2.add(e)

        queries_per_q.append(qs2[: max(1, args.num_queries)])
        entities_per_q.append(ents2[:5])

    flat_queries: List[str] = []
    offsets: List[Tuple[int, int]] = []
    cur = 0
    for qs in queries_per_q:
        flat_queries.extend(qs)
        offsets.append((cur, cur + len(qs)))
        cur += len(qs)

    flat_docs_lists = orchestrator.run_stage(
        "retrieval",
        call_retriever_batch,
        args.retrieval_url,
        flat_queries,
        args.retr_topk_per_query,
    )

    retrieved_per_q: List[List[List[Dict[str, Any]]]] = []
    for a, b in offsets:
        retrieved_per_q.append(flat_docs_lists[a:b])

    ctx_docs_per_q: List[List[Dict[str, Any]]] = []
    for q, doc_lists in zip(questions, retrieved_per_q):
        fused = fuse_rrf(doc_lists, rrf_k=args.rrf_k)
        top_docs = rerank_light(
            q,
            fused,
            topn=args.fused_topn,
            out_k=args.ctx_topk,
        )
        ctx_docs_per_q.append(top_docs)

    ans_prompts = []
    for q, docs in zip(questions, ctx_docs_per_q):
        sysm, usrm = build_answer_prompt(
            q,
            docs,
            max_passage_chars=args.max_passage_chars,
        )
        ans_prompts.append(to_prompt(sysm, usrm))

    answer_texts = orchestrator.run_stage(
        "answer_generation",
        vllm_generate_full,
        llm,
        ans_prompts,
        sampling_answer,
    )
    preds = [safe_parse_answer_output(x) for x in answer_texts]

    judge_prompts = []
    for q, pred, docs in zip(questions, preds, ctx_docs_per_q):
        sysm, usrm = build_judge_prompt(
            q,
            pred,
            docs,
            max_passage_chars=args.max_passage_chars,
        )
        judge_prompts.append(to_prompt(sysm, usrm))

    judge_texts = orchestrator.run_stage(
        "judge_generation",
        vllm_generate_full,
        llm,
        judge_prompts,
        sampling_judge,
    )
    judge_infos = [safe_parse_judge_output(x) for x in judge_texts]

    final_preds = preds[:]
    supported = [False] * len(final_preds)
    for i, info in enumerate(judge_infos):
        ok = bool(info.get("supported", False))
        supported[i] = ok
        if ok:
            canon = (info.get("canonical_answer") or "").strip()
            quote = (info.get("quote") or "").strip()
            if canon:
                final_preds[i] = postprocess_answer(canon)
            elif quote:
                final_preds[i] = postprocess_answer(quote)
            else:
                final_preds[i] = preds[i].strip()

    if args.enable_retry:
        fail_idx = [i for i, ok in enumerate(supported) if not ok]
        if fail_idx:
            retry_flat_queries = []
            retry_offsets = []
            cur2 = 0
            for i in fail_idx:
                q = questions[i]
                pred = final_preds[i]
                ents = entities_per_q[i]

                rq = []
                rq.extend(queries_per_q[i])
                rq.extend(ents)
                if pred:
                    rq.append(f"{q} {pred}")
                    rq.append(pred)

                seen = set()
                rq2 = []
                for x in rq:
                    x = x.strip()
                    if x and x not in seen:
                        rq2.append(x)
                        seen.add(x)
                rq2 = rq2[: max(1, args.retry_num_queries)]

                retry_flat_queries.extend(rq2)
                retry_offsets.append((cur2, cur2 + len(rq2), i))
                cur2 += len(rq2)

            retry_docs_lists = orchestrator.run_stage(
                "retry_retrieval",
                call_retriever_batch,
                args.retrieval_url,
                retry_flat_queries,
                args.retry_retr_topk_per_query,
            )

            retry_new_ctx: Dict[int, List[Dict[str, Any]]] = {}
            retry_ans_prompts = []
            order = []
            for a, b, i in retry_offsets:
                q = questions[i]
                doc_lists = retry_docs_lists[a:b]
                fused = fuse_rrf(doc_lists, rrf_k=args.rrf_k)
                top_docs = rerank_light(
                    q,
                    fused,
                    topn=args.fused_topn,
                    out_k=args.ctx_topk,
                )
                retry_new_ctx[i] = top_docs
                sysm, usrm = build_answer_prompt(
                    q,
                    top_docs,
                    max_passage_chars=args.max_passage_chars,
                )
                retry_ans_prompts.append(to_prompt(sysm, usrm))
                order.append(i)

            retry_answer_texts = orchestrator.run_stage(
                "retry_answer_generation",
                vllm_generate_full,
                llm,
                retry_ans_prompts,
                sampling_answer,
            )
            retry_preds = [safe_parse_answer_output(x) for x in retry_answer_texts]

            retry_judge_prompts = []
            for j, i in enumerate(order):
                q = questions[i]
                pred = retry_preds[j]
                docs = retry_new_ctx[i]
                sysm, usrm = build_judge_prompt(
                    q,
                    pred,
                    docs,
                    max_passage_chars=args.max_passage_chars,
                )
                retry_judge_prompts.append(to_prompt(sysm, usrm))

            retry_judge_texts = orchestrator.run_stage(
                "retry_judge_generation",
                vllm_generate_full,
                llm,
                retry_judge_prompts,
                sampling_judge,
            )
            retry_infos = [safe_parse_judge_output(x) for x in retry_judge_texts]

            for j, i in enumerate(order):
                info = retry_infos[j]
                ok = bool(info.get("supported", False))
                if ok:
                    canon = (info.get("canonical_answer") or "").strip()
                    quote = (info.get("quote") or "").strip()
                    final_preds[i] = postprocess_answer(
                        canon or quote or retry_preds[j].strip()
                    )
                    supported[i] = True
                    ctx_docs_per_q[i] = retry_new_ctx[i]
                else:
                    supported[i] = False

    fallback_idx = []
    for i in range(len(final_preds)):
        pred = final_preds[i].strip()
        if not pred or pred.lower() in (
            "unknown",
            "i don't know",
            "not sure",
            "",
        ):
            fallback_idx.append(i)

    fallback_source = ["retrieval"] * len(final_preds)

    if fallback_idx:
        fb_prompts = []
        for i in fallback_idx:
            sysm, usrm = build_fallback_prompt(questions[i])
            fb_prompts.append(to_prompt(sysm, usrm))

        fb_texts = orchestrator.run_stage(
            "fallback_generation",
            vllm_generate_full,
            llm,
            fb_prompts,
            sampling_answer,
        )

        for j, i in enumerate(fallback_idx):
            fb_ans = safe_parse_answer_output(fb_texts[j])
            if fb_ans and fb_ans.lower() not in (
                "unknown",
                "i don't know",
                "not sure",
                "",
            ):
                final_preds[i] = fb_ans
                fallback_source[i] = "fallback_parametric"
            else:
                if not final_preds[i]:
                    final_preds[i] = "unknown"
                fallback_source[i] = "fallback_failed"

    return {
        "ids": ids,
        "questions": questions,
        "golds": golds,
        "final_preds": final_preds,
        "queries_per_q": queries_per_q,
        "entities_per_q": entities_per_q,
        "supported": supported,
        "fallback_source": fallback_source,
        "trace": orchestrator.get_trace(),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_path", required=True)
    ap.add_argument(
        "--retrieval_url",
        default="http://127.0.0.1:8000/retrieve",
    )

    ap.add_argument("--num_queries", type=int, default=3)
    ap.add_argument("--retr_topk_per_query", type=int, default=5)
    ap.add_argument("--rrf_k", type=int, default=60)
    ap.add_argument("--fused_topn", type=int, default=50)
    ap.add_argument("--ctx_topk", type=int, default=8)
    ap.add_argument("--max_passage_chars", type=int, default=900)

    ap.add_argument("--enable_retry", action="store_true")
    ap.add_argument("--retry_num_queries", type=int, default=4)
    ap.add_argument("--retry_retr_topk_per_query", type=int, default=5)

    ap.add_argument("--judge_max_tokens", type=int, default=192)

    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--rewrite_max_tokens", type=int, default=128)
    ap.add_argument("--max_samples", type=int, default=0, help="0 = all")
    ap.add_argument(
        "--out",
        default="popqa_agentic_rag_preds_fallback.jsonl",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vllm_max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.5)

    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    ds = load_dataset("akariasai/PopQA", split="test")
    if args.max_samples and args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        max_model_len=args.vllm_max_model_len,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    sampling_answer = SamplingParams(
        temperature=0.7,
        top_p=0.8,
        max_tokens=args.max_new_tokens,
    )
    sampling_rewrite = SamplingParams(
        temperature=0.7,
        top_p=0.8,
        max_tokens=args.rewrite_max_tokens,
    )
    sampling_judge = SamplingParams(
        temperature=0.7,
        top_p=0.8,
        max_tokens=args.judge_max_tokens,
    )

    em_total = 0
    n = 0
    n_fallback = 0
    n_fallback_correct = 0
    t_rewrite = 0.0
    t_retr = 0.0
    t_gen = 0.0
    t_judge = 0.0
    t_retry = 0.0
    t_fallback = 0.0
    t0 = time.time()

    with open(args.out, "w", encoding="utf-8") as f_out:
        total_batches = (len(ds) + args.batch_size - 1) // args.batch_size
        pbar = tqdm(
            range(0, len(ds), args.batch_size),
            total=total_batches,
            desc="Batches",
        )

        for start in pbar:
            batch = ds.select(range(start, min(start + args.batch_size, len(ds))))
            questions = [ex["question"] for ex in batch]
            raw_golds = [ex["possible_answers"] for ex in batch]
            golds = [json.loads(x) if isinstance(x, str) else x for x in raw_golds]
            ids = [int(ex["id"]) for ex in batch]

            batch_em_total = 0
            batch_n = 0

            orchestrator = CamelWorkforceOrchestrator()

            batch_out = process_batch_with_camel_workforce(
                orchestrator=orchestrator,
                questions=questions,
                ids=ids,
                golds=golds,
                llm=llm,
                tokenizer=tokenizer,
                args=args,
                sampling_rewrite=sampling_rewrite,
                sampling_answer=sampling_answer,
                sampling_judge=sampling_judge,
            )

            for _id, q, pred, gts, qs, ents, ok, fb_src in zip(
                batch_out["ids"],
                batch_out["questions"],
                batch_out["final_preds"],
                batch_out["golds"],
                batch_out["queries_per_q"],
                batch_out["entities_per_q"],
                batch_out["supported"],
                batch_out["fallback_source"],
            ):
                em = em_max_over_ground_truths(pred, gts)
                em_total += em
                n += 1
                batch_em_total += em
                batch_n += 1

                if fb_src.startswith("fallback"):
                    n_fallback += 1
                    if em == 1:
                        n_fallback_correct += 1

                f_out.write(
                    json.dumps(
                        {
                            "id": _id,
                            "question": q,
                            "pred": pred,
                            "em": em,
                            "gold": gts,
                            "queries": qs,
                            "entities": ents,
                            "judge_supported": bool(ok),
                            "answer_source": fb_src,
                            "used_camel_workforce": True,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            for item in batch_out["trace"]:
                stage = item["stage"]
                elapsed = item["elapsed"]
                if stage == "rewrite_generation":
                    t_rewrite += elapsed
                elif stage == "retrieval":
                    t_retr += elapsed
                elif stage == "answer_generation":
                    t_gen += elapsed
                elif stage == "judge_generation":
                    t_judge += elapsed
                elif stage == "fallback_generation":
                    t_fallback += elapsed
                elif stage.startswith("retry_"):
                    t_retry += elapsed

            current_em = em_total / max(n, 1)
            batch_em = batch_em_total / max(batch_n, 1)
            pbar.set_postfix(
                {
                    "done": f"{n}/{len(ds)}",
                    "em": f"{current_em:.4f}",
                    "batch_em": f"{batch_em:.4f}",
                    "fb": n_fallback,
                }
            )

            print(
                f"[Progress] done={n}/{len(ds)} | "
                f"current_em={current_em:.4f} ({em_total}/{n}) | "
                f"batch_em={batch_em:.4f} ({batch_em_total}/{batch_n}) | "
                f"fallback={n_fallback} (correct={n_fallback_correct})"
            )

    total_time = time.time() - t0
    em = em_total / max(n, 1)
    qps = n / total_time if total_time > 0 else 0.0
    fb_em = n_fallback_correct / max(n_fallback, 1)
    print(f"\n{'=' * 60}")
    print(f"EM = {em:.4f} ({em_total}/{n})")
    print(f"Fallback used: {n_fallback}/{n} " f"({100 * n_fallback / max(n, 1):.1f}%)")
    print(f"Fallback EM: {fb_em:.4f} " f"({n_fallback_correct}/{n_fallback})")
    print(f"Total time: {total_time:.1f}s | QPS: {qps:.2f} samples/s")
    print(
        f"Rewrite: {t_rewrite:.1f}s | Retrieval: {t_retr:.1f}s | "
        f"Answer: {t_gen:.1f}s | Judge: {t_judge:.1f}s | "
        f"Retry: {t_retry:.1f}s | Fallback: {t_fallback:.1f}s"
    )
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
