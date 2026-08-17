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
"""Minimal local-wiki search tool backed by a configurable FAISS index."""

from __future__ import annotations

import threading
from typing import Any

import requests
from camel.embeddings import BaseEmbedding
from camel.storages import FaissStorage, VectorDBQuery


class SGLangEmbedding(BaseEmbedding):
    """Embedding client for an OpenAI-compatible SGLang embedding server."""

    def __init__(
        self,
        url: str = "http://localhost:30001",
        model: str = "Qwen/Qwen3-Embedding-8B",
        timeout: float = 60.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.dim: int | None = None

    def embed_list(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        response = requests.post(
            f"{self.url}/v1/embeddings",
            json={"input": texts, "model": self.model},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()["data"]
        return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]

    def get_output_dim(self) -> int:
        if self.dim is None:
            self.dim = len(self.embed_list(["test"])[0])
        return self.dim


index_dir = "data/hotpotqa/faiss_hotpotqa"
collection_name = "hotpotqa_articles"
embedding_url = "http://localhost:30001"
embedding_model = "Qwen/Qwen3-Embedding-8B"
embedding: SGLangEmbedding | None = None
storage: FaissStorage | None = None
components_lock = threading.Lock()


def configure_search(
    db_path: str = "data/hotpotqa/faiss_hotpotqa",
    sglang_url: str = "http://localhost:30001",
    sglang_model: str = "Qwen/Qwen3-Embedding-8B",
    collection: str = "hotpotqa_articles",
) -> None:
    """Configure the search tool before first use."""
    global index_dir, embedding_url, embedding_model, embedding, storage
    global collection_name
    with components_lock:
        index_dir = db_path
        embedding_url = sglang_url
        embedding_model = sglang_model
        collection_name = collection
        embedding = None
        storage = None


def get_search_components() -> tuple[SGLangEmbedding, FaissStorage]:
    """Load the embedding client and FAISS storage lazily."""
    global embedding, storage
    with components_lock:
        if embedding is None:
            embedding = SGLangEmbedding(url=embedding_url, model=embedding_model)
        if storage is None:
            storage = FaissStorage(
                vector_dim=embedding.get_output_dim(),
                storage_path=index_dir,
                collection_name=collection_name,
                index_type="IVFFlat",
            )
    return embedding, storage


def search_engine(
    query: str,
    top_k: int = 5,
    reverse: bool = False,
) -> list[dict[str, Any]]:
    """Search local wiki database for information related to the query.

    Use this tool to find relevant local wiki database article snippets that may
    contain answers to factual questions.

    Args:
        query (str): The search query (e.g., "Scott Derrickson nationality").
        top_k (int): Number of results to return. (default: 5)
        reverse (bool): Whether to reverse the order of results. (default: False)

    Returns:
        list[dict[str, Any]]: A list of search results, each containing:
            - 'result_id': Result number (1-indexed).
            - 'title': The local wiki database article title.
            - 'description': A snippet of the article content.
            - 'url': A placeholder URL for the article.

            Example result:
            {
                'result_id': 1,
                'title': 'Scott Derrickson',
                'description': 'Scott Derrickson (born July 16, 1966) is an
                    American director, screenwriter and producer...',
                'url': 'https://en.wikipedia.org/wiki/Scott_Derrickson'
            }
    """
    embedder, vector_store = get_search_components()
    query_vector = embedder.embed_list([query])[0]
    results = vector_store.query(VectorDBQuery(query_vector=query_vector, top_k=top_k))
    ordered_results = list(reversed(results)) if reverse else results

    output = []
    num_results = len(ordered_results)
    for idx, result in enumerate(ordered_results):
        title = result.record.payload["title"]
        text = result.record.payload["text"]
        description = text.split("\n", 1)[1] if "\n" in text else text
        result_id = (num_results - idx) if reverse else (idx + 1)
        output.append(
            {
                "result_id": result_id,
                "title": title,
                "description": description,
                "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
            }
        )
    return output
