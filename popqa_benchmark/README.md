## Dataset

This benchmark uses the PopQA dataset from Hugging Face:

- `akariasai/PopQA`

## Environment variables

Copy `.env.example` to `.env` and set the values if needed.

```bash
cp .env.example .env
```

## Run

Example command:

```bash
popqa-workforce \
  --model-path Qwen2.5-7B-Instruct \
  --llm-base-url http://127.0.0.1:8001/v1 \
  --retrieval-url http://127.0.0.1:8000/retrieve \
  --batch-size 64 \
  --concurrency 16 \
  --num-queries 5 \
  --retr-topk-per-query 5 \
  --ctx-topk 5 \
  --max-new-tokens 128 \
  --rewrite-max-tokens 128 \
  --judge-max-tokens 192 \
  --enable-retry \
  --max-samples 100 \
  --out outputs/popqa_100.jsonl
```

You can also run it with Python directly:

```bash
python -m popqa_benchmark.main --model-path Qwen2.5-7B-Instruct --max-samples 100
```
