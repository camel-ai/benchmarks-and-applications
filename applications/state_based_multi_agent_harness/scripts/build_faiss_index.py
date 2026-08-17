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
"""Build the local HotpotQA or MuSiQue FAISS search collection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from camel.storages import FaissStorage, VectorDBQuery, VectorRecord
from tqdm import tqdm

from camel_harness.tool.search import SGLangEmbedding


DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DATASET_DEFAULTS = {
    "hotpotqa": {
        "data_path": Path("data/hotpotqa/hotpot_dev_distractor_v1.json"),
        "db_path": Path("data/hotpotqa/faiss_hotpotqa"),
        "collection_name": "hotpotqa_articles",
        "test_query": "Scott Derrickson nationality",
    },
    "musique": {
        "data_path": Path("data/musique/musique_ans_v1.0_dev.jsonl"),
        "db_path": Path("data/musique/faiss_musique"),
        "collection_name": "musique_articles",
        "test_query": "Who is the spouse of the Green performer?",
    },
}


def load_hotpotqa_articles(data_path: Path) -> list[dict[str, str]]:
    """Load one article per unique title from a HotpotQA distractor JSON."""
    with data_path.open(encoding="utf-8") as data_file:
        examples: list[dict[str, Any]] = json.load(data_file)

    articles_by_title: dict[str, dict[str, str]] = {}
    for example in examples:
        context = example["context"]
        if isinstance(context, dict):
            entries = zip(context["title"], context["sentences"])
        else:
            entries = context
        for title, sentences in entries:
            if title in articles_by_title:
                continue
            # Preserve the benchmark's original sentence spacing. This matches
            # the C2C reference builder and therefore reproduces its vectors.
            content = " ".join(sentences)
            articles_by_title[title] = {
                "title": title,
                "content": content,
            }
    return list(articles_by_title.values())


def load_musique_articles(data_path: Path) -> list[dict[str, str]]:
    """Load unique title/text pairs from a MuSiQue JSONL file."""
    seen: set[tuple[str, str]] = set()
    articles: list[dict[str, str]] = []
    with data_path.open(encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            if not line.strip():
                continue
            try:
                example: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {data_path}:{line_number}"
                ) from error
            for paragraph in example["paragraphs"]:
                title = paragraph["title"].strip()
                content = paragraph["paragraph_text"].strip()
                key = (title, content)
                if key in seen:
                    continue
                seen.add(key)
                articles.append({"title": title, "content": content})
    return articles


def build_index(
    articles: list[dict[str, str]],
    db_path: Path,
    collection_name: str,
    embedding: SGLangEmbedding,
    batch_size: int,
    overwrite: bool,
    index_type: str = "IVFFlat",
) -> FaissStorage:
    """Embed articles and persist a CAMEL-compatible FAISS collection."""
    index_path = db_path / f"{collection_name}.index"
    metadata_path = db_path / f"{collection_name}.metadata"
    if not overwrite and (index_path.exists() or metadata_path.exists()):
        raise FileExistsError(
            f"Index already exists at {db_path}; pass --overwrite to replace it"
        )

    storage = FaissStorage(
        vector_dim=embedding.get_output_dim(),
        storage_path=str(db_path),
        collection_name=collection_name,
        index_type=index_type,
    )
    if overwrite:
        storage.delete_collection()

    for start in tqdm(range(0, len(articles), batch_size)):
        batch = articles[start : start + batch_size]
        texts = [f"{article['title']}\n{article['content']}" for article in batch]
        vectors = embedding.embed_list(texts)
        records = [
            VectorRecord(
                vector=vector,
                payload={"title": article["title"], "text": text},
            )
            for vector, article, text in zip(vectors, batch, texts)
        ]
        storage.add(records)
    return storage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASET_DEFAULTS), required=True)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--db-path", type=Path)
    parser.add_argument("--collection-name")
    parser.add_argument("--embedding-url", default="http://localhost:30001")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--test-query")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")

    defaults = DATASET_DEFAULTS[args.dataset]
    data_path = args.data_path or defaults["data_path"]
    db_path = args.db_path or defaults["db_path"]
    collection_name = args.collection_name or defaults["collection_name"]
    test_query = args.test_query or defaults["test_query"]
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    loaders: dict[str, Callable[[Path], list[dict[str, str]]]] = {
        "hotpotqa": load_hotpotqa_articles,
        "musique": load_musique_articles,
    }
    print(f"Loading {args.dataset} documents from {data_path}...")
    articles = loaders[args.dataset](data_path)
    print(f"Found {len(articles)} unique documents")

    embedding = SGLangEmbedding(
        url=args.embedding_url,
        model=args.embedding_model,
        timeout=args.request_timeout,
    )
    print(f"Embedding documents and building {collection_name}...")
    storage = build_index(
        articles=articles,
        db_path=db_path,
        collection_name=collection_name,
        embedding=embedding,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )

    query_vector = embedding.embed_list([test_query])[0]
    results = storage.query(VectorDBQuery(query_vector=query_vector, top_k=3))
    print("\nTest search:")
    for rank, result in enumerate(results, start=1):
        payload = result.record.payload
        print(f"[{rank}] {result.similarity:.3f} {payload['title']}")
    print(f"\nDatabase built at: {db_path}")
    print(f"Total documents indexed: {len(articles)}")


if __name__ == "__main__":
    main()
