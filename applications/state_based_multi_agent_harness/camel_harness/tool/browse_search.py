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
"""BrowseComp-Plus search tools backed by the released sharded FAISS index."""

from __future__ import annotations

import glob
import logging
import pickle
import threading
from itertools import chain
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

DEFAULT_INDEX_PATH = "data/BrowseCompPlus/indexes/qwen3-embedding-8b/corpus.*.pkl"
DEFAULT_CORPUS_PATH = "data/browsecomp-plus-corpus"
DEFAULT_EMBEDDING_URL = "http://localhost:30001"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"
DEFAULT_TASK_PREFIX = "Query: "
DEFAULT_SNIPPET_MAX_TOKENS = 512
DEFAULT_SNIPPET_TOKENIZER = "Qwen/Qwen3-Embedding-8B"


class SGLangEmbedding:
    """Small client for an OpenAI-compatible SGLang embedding endpoint."""

    def __init__(
        self,
        url: str = DEFAULT_EMBEDDING_URL,
        model: str = DEFAULT_EMBEDDING_MODEL,
        timeout: float = 60.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def embed_list(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(
            f"{self.url}/v1/embeddings",
            json={"input": texts, "model": self.model},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        return [item["embedding"] for item in ordered]


class BrowseCompPlusSearcher:
    """Search the BrowseComp-Plus corpus using its sharded dense index."""

    def __init__(
        self,
        index_path: str,
        corpus_path: str = DEFAULT_CORPUS_PATH,
        embedding_url: str = DEFAULT_EMBEDDING_URL,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        task_prefix: str = DEFAULT_TASK_PREFIX,
        snippet_max_tokens: int | None = DEFAULT_SNIPPET_MAX_TOKENS,
        snippet_tokenizer: str = DEFAULT_SNIPPET_TOKENIZER,
        use_gpu: bool = True,
    ) -> None:
        self.task_prefix = task_prefix
        self.snippet_max_tokens = snippet_max_tokens
        self.embedding = SGLangEmbedding(
            url=embedding_url,
            model=embedding_model,
        )
        self.index, self.lookup = self._load_faiss_index(
            index_path=index_path,
            use_gpu=use_gpu,
        )
        self.docid_to_text = self._load_corpus(corpus_path)
        self.tokenizer = self._load_tokenizer(snippet_tokenizer)

    @staticmethod
    def _load_faiss_index(
        index_path: str,
        use_gpu: bool,
    ) -> tuple[Any, list[str]]:
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                "BrowseComp search requires faiss and numpy in the active "
                "environment."
            ) from exc

        index_files = sorted(glob.glob(index_path))
        if not index_files:
            raise FileNotFoundError(f"No BrowseComp index shards match: {index_path}")

        def load_shard(path: str) -> tuple[Any, list[str]]:
            with open(path, "rb") as shard_file:
                representations, lookup = pickle.load(shard_file)
            return np.asarray(representations, dtype=np.float32), list(lookup)

        first_representations, first_lookup = load_shard(index_files[0])
        index = faiss.IndexFlatIP(first_representations.shape[1])
        shards = chain(
            [(first_representations, first_lookup)],
            (load_shard(path) for path in index_files[1:]),
        )
        lookup: list[str] = []
        for representations, shard_lookup in shards:
            index.add(representations)
            lookup.extend(str(docid) for docid in shard_lookup)

        if use_gpu and faiss.get_num_gpus() > 0:
            logger.info("Moving BrowseComp index to available GPU(s)")
            options = faiss.GpuMultipleClonerOptions()
            options.shard = True
            options.useFloat16 = True
            index = faiss.index_cpu_to_all_gpus(index, options)

        logger.info(
            "Loaded %d BrowseComp index shards with %d passages",
            len(index_files),
            len(lookup),
        )
        return index, lookup

    @staticmethod
    def _load_corpus(corpus_path: str) -> dict[str, str]:
        path = Path(corpus_path).expanduser()
        parquet_files = sorted(path.glob("data/*.parquet")) if path.is_dir() else []
        if parquet_files:
            try:
                import pyarrow.parquet as parquet
            except ImportError as exc:
                raise RuntimeError(
                    "Loading the local BrowseComp corpus requires pyarrow."
                ) from exc

            corpus: dict[str, str] = {}
            for parquet_path in parquet_files:
                parquet_file = parquet.ParquetFile(parquet_path)
                for batch in parquet_file.iter_batches(
                    columns=["docid", "text"],
                    batch_size=2048,
                ):
                    columns = batch.to_pydict()
                    corpus.update(
                        zip(
                            map(str, columns["docid"]),
                            map(str, columns["text"]),
                        )
                    )
            logger.info(
                "Loaded %d BrowseComp corpus passages from %d parquet files",
                len(corpus),
                len(parquet_files),
            )
            return corpus

        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "BrowseComp search requires the datasets package in the active "
                "environment."
            ) from exc

        source = str(path) if path.exists() else corpus_path
        dataset = load_dataset(source, split="train")
        corpus = {str(row["docid"]): str(row["text"]) for row in dataset}
        logger.info("Loaded %d BrowseComp corpus passages", len(corpus))
        return corpus

    def _load_tokenizer(self, tokenizer_name: str) -> Any | None:
        if not self.snippet_max_tokens or self.snippet_max_tokens <= 0:
            return None
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Snippet truncation requires transformers in the active "
                "environment. Use --snippet-max-tokens 0 to disable it."
            ) from exc
        return AutoTokenizer.from_pretrained(tokenizer_name)

    def _truncate_snippet(self, text: str) -> str:
        if self.tokenizer is None or not self.snippet_max_tokens:
            return text
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.snippet_max_tokens,
            return_attention_mask=False,
        )
        return self.tokenizer.decode(
            encoded["input_ids"],
            skip_special_tokens=True,
        )

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the top matching BrowseComp-Plus corpus passages."""
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("BrowseComp search requires numpy.") from exc

        query_embedding = self.embedding.embed_list([self.task_prefix + query])[0]
        query_vector = np.asarray([query_embedding], dtype=np.float32)
        scores, indices = self.index.search(query_vector, top_k)

        results: list[dict[str, Any]] = []
        for score, index_position in zip(scores[0], indices[0]):
            position = int(index_position)
            if position < 0 or position >= len(self.lookup):
                continue
            docid = self.lookup[position]
            text = self.docid_to_text.get(docid)
            if text is None:
                continue
            results.append(
                {
                    "docid": docid,
                    "score": float(score),
                    "snippet": self._truncate_snippet(text),
                }
            )
        return results

    def get_document(self, docid: str) -> dict[str, str] | None:
        """Return a full BrowseComp-Plus document by identifier."""
        normalized_docid = str(docid)
        text = self.docid_to_text.get(normalized_docid)
        if text is None:
            return None
        return {"docid": normalized_docid, "text": text}


_config: dict[str, Any] = {}
_searcher: BrowseCompPlusSearcher | None = None
_searcher_lock = threading.Lock()


def configure_browse_search(
    index_path: str = DEFAULT_INDEX_PATH,
    corpus_path: str = DEFAULT_CORPUS_PATH,
    embedding_url: str = DEFAULT_EMBEDDING_URL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    task_prefix: str = DEFAULT_TASK_PREFIX,
    snippet_max_tokens: int | None = DEFAULT_SNIPPET_MAX_TOKENS,
    snippet_tokenizer: str = DEFAULT_SNIPPET_TOKENIZER,
    use_gpu: bool = True,
) -> None:
    """Configure and reset the lazily loaded BrowseComp searcher."""
    global _config, _searcher
    with _searcher_lock:
        _config = {
            "index_path": index_path,
            "corpus_path": corpus_path,
            "embedding_url": embedding_url,
            "embedding_model": embedding_model,
            "task_prefix": task_prefix,
            "snippet_max_tokens": snippet_max_tokens,
            "snippet_tokenizer": snippet_tokenizer,
            "use_gpu": use_gpu,
        }
        _searcher = None


def _get_searcher() -> BrowseCompPlusSearcher:
    global _searcher
    with _searcher_lock:
        if _searcher is None:
            config = _config or {
                "index_path": DEFAULT_INDEX_PATH,
                "corpus_path": DEFAULT_CORPUS_PATH,
                "embedding_url": DEFAULT_EMBEDDING_URL,
                "embedding_model": DEFAULT_EMBEDDING_MODEL,
                "task_prefix": DEFAULT_TASK_PREFIX,
                "snippet_max_tokens": DEFAULT_SNIPPET_MAX_TOKENS,
                "snippet_tokenizer": DEFAULT_SNIPPET_TOKENIZER,
                "use_gpu": True,
            }
            _searcher = BrowseCompPlusSearcher(**config)
        return _searcher


def search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Search BrowseComp-Plus for passages relevant to a research query.

    Args:
        query: A focused web-style search query.
        top_k: Number of passages to return.

    Returns:
        Matching passages with ``docid``, similarity ``score``, and a text
        ``snippet``. Use ``get_document`` when the complete document is
        needed.
    """
    return _get_searcher().search(query=query, top_k=top_k)


def get_document(docid: str) -> dict[str, str] | None:
    """Retrieve the complete text for a BrowseComp-Plus search result.

    Args:
        docid: A document identifier returned by ``browse_search``.

    Returns:
        The document identifier and full text, or ``None`` when it is unknown.
    """
    return _get_searcher().get_document(docid)


# Descriptive aliases for callers that use HotpotQA search in the same process.
browse_search = search
browse_get_document = get_document
