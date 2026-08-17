# CAMEL Research-Agent Evaluation

This use case reproduces the State-based Multi-agent Harness application from Section 6.1. That section describes two modes of the harness, exposed by this repository as `multi` and `tool`:

- `multi`: **Native-Tool Mode**, which preserves the original
  tool-call and tool-response messages in the main agent's chat history;
- `tool`: **User-Assistant Mode**, which represents each completed
  state action as an explicit user instruction followed by an assistant reply
  in the main agent's chat history.

The `single` mode is included as the single-agent baseline used for comparison
and as a lightweight smoke test.

## Setup

```bash
git clone --filter=blob:none --sparse \
  https://github.com/camel-ai/benchmarks-and-applications.git
cd benchmarks-and-applications
git sparse-checkout set applications/state_based_multi_agent_harness
cd applications/state_based_multi_agent_harness
conda create -n camel_harness python=3.10 -y
conda activate camel_harness
python -m pip install -e '.[evaluation]'
```

Put the HotpotQA and MuSiQue files at
`data/hotpotqa/hotpot_dev_distractor_v1.json` and
`data/musique/musique_ans_v1.0_dev.jsonl`. The evaluation commands assume an
OpenAI-compatible model endpoint at `http://localhost:30000/v1` and an
embedding endpoint at `http://localhost:30001`; start those services separately.

## Build the FAISS databases

Build the HotpotQA collection:

```bash
python scripts/build_faiss_index.py \
  --dataset hotpotqa \
  --data-path data/hotpotqa/hotpot_dev_distractor_v1.json \
  --db-path data/hotpotqa/faiss_hotpotqa \
  --embedding-url http://localhost:30001 \
  --embedding-model Qwen/Qwen3-Embedding-0.6B \
  --batch-size 2048
```

The command writes `hotpotqa_articles.index` and
`hotpotqa_articles.metadata` under `data/hotpotqa/faiss_hotpotqa/`.

```text
data/hotpotqa/faiss_hotpotqa/
├── hotpotqa_articles.index
└── hotpotqa_articles.metadata
```

Build the MuSiQue collection:

```bash
python scripts/build_faiss_index.py \
  --dataset musique \
  --data-path data/musique/musique_ans_v1.0_dev.jsonl \
  --db-path data/musique/faiss_musique \
  --embedding-url http://localhost:30001 \
  --embedding-model Qwen/Qwen3-Embedding-0.6B \
  --batch-size 2048
```

BrowseComp-Plus uses its released Qwen3-Embedding-8B index. Keep the question file at:

```text
data/BrowseCompPlus/data/browsecomp_qa_pairs.jsonl
```

Download and place the released BrowseComp-Plus data from Hugging Face:

- Index shards: download `qwen3-embedding-8b/*` from
  https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes and place
  the files under `data/BrowseCompPlus/indexes/qwen3-embedding-8b/`.
- Corpus: download https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus
  and place its files under `data/browsecomp-plus-corpus/`.

After placement, the default paths should match:

```text
data/BrowseCompPlus/indexes/qwen3-embedding-8b/corpus.*.pkl
data/browsecomp-plus-corpus/data/*.parquet
```

## Benchmark evaluation

```bash
python scripts/evaluate_hotpotqa.py \
  --mode "$mode" \
  --limit 200 \
  --max-iteration 10 \
  --model-url http://localhost:30000/v1 \
  --embedding-url http://localhost:30001 \
  --embedding-model Qwen/Qwen3-Embedding-0.6B \
  --output "local/evaluation/hotpotqa_${mode}"
```

```bash
python scripts/evaluate_musique.py \
  --mode "$mode" \
  --limit 200 \
  --model-url http://localhost:30000/v1 \
  --embedding-url http://localhost:30001 \
  --embedding-model Qwen/Qwen3-Embedding-0.6B \
  --output "local/evaluation/musique_${mode}"
```

```bash
python scripts/evaluate_browsecomp.py \
  --mode "$mode" \
  --limit 200 \
  --model-url http://localhost:30000/v1 \
  --embedding-url http://localhost:30001 \
  --embedding-model Qwen/Qwen3-Embedding-8B \
  --output "local/evaluation/browsecomp_${mode}"
```
