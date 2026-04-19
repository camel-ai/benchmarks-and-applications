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
"""
 RAG  -  CAMEL

:
1. HybridRetriever:  + BM25  + RRF
2. : /，
3. :  Cohere Rerank API  Top-K （）
4. :  BM25/Reranker ，
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
import re
import nltk
from nltk.tokenize import sent_tokenize

from camel.storages.vectordb_storages import ChromaStorage, VectorRecord, VectorDBQuery
from camel.embeddings import (
    OpenAICompatibleEmbedding,
    SentenceTransformerEncoder,
)

# BM25 （）
try:
    from rank_bm25 import BM25Okapi

    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False

# Cohere （）
try:
    import cohere

    COHERE_AVAILABLE = True
except ImportError:
    COHERE_AVAILABLE = False


class EnhancedPaperRAGSystem:
    """
     RAG

    :
    -  (Hybrid Retrieval):  + BM25 + RRF
    -  (Semantic Chunking): /
    -  (Reranking): Cohere Rerank API ()
    - :
    """

    def __init__(
        self,
        embedding_model_type: str = "sentence-transformers",
        embedding_model_name: str = "all-MiniLM-L6-v2",
        embedding_api_key: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        chunk_size: int = 500,  #  chunk_size
        storage_path: Optional[Path] = None,
        enable_bm25: bool = True,
        enable_reranker: bool = False,
        cohere_api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
         RAG

        Args:
            embedding_model_type:
            embedding_model_name:
            embedding_api_key: API （API）
            embedding_base_url: API URL（API）
            chunk_size: （）
            storage_path:
            enable_bm25:  BM25
            enable_reranker:  Cohere
            cohere_api_key: Cohere API Key（）
            logger:
        """
        self.logger = logger or logging.getLogger(__name__)
        self.chunk_size = chunk_size
        self.storage_path = storage_path or Path("memory/vector_db_enhanced")
        self.storage_path.mkdir(parents=True, exist_ok=True)

        #
        try:
            if embedding_model_type == "sentence-transformers":
                self.embedding_model = SentenceTransformerEncoder(
                    model_name=embedding_model_name
                )
                vector_dim = 384  # all-MiniLM-L6-v2
                self.logger.info(
                    f"✅ Local embedding model initialized: {embedding_model_name}"
                )

            elif embedding_model_type == "openai-compatible":
                self.embedding_model = OpenAICompatibleEmbedding(
                    model_type=embedding_model_name,
                    api_key=embedding_api_key,
                    url=embedding_base_url,
                )
                #
                if "text-embedding-3-large" in embedding_model_name:
                    vector_dim = 3072
                elif "text-embedding-3-small" in embedding_model_name:
                    vector_dim = 1536
                else:
                    vector_dim = 1536
                self.logger.info(
                    f"✅ API embedding model initialized: {embedding_model_name}"
                )
            else:
                raise ValueError(
                    f"Unsupported embedding_model_type: {embedding_model_type}"
                )

        except Exception as e:
            self.logger.error(f"❌ Failed to initialize embedding model: {e}")
            raise

        #
        try:
            self.vector_db = ChromaStorage(
                vector_dim=vector_dim,
                collection_name="paper_content_enhanced",
                client_type="persistent",
                path=str(self.storage_path),
            )
            self.logger.info(f"✅ Vector database initialized at: {self.storage_path}")
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize vector database: {e}")
            raise

        #  BM25 （）
        self.enable_bm25 = enable_bm25 and BM25_AVAILABLE
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_corpus: List[str] = []  #
        self.bm25_metadata: List[Dict[str, Any]] = []  #

        if enable_bm25:
            if BM25_AVAILABLE:
                self.logger.info("✅ BM25 keyword retrieval enabled")
            else:
                self.logger.warning(
                    "⚠️  BM25 not available (install: pip install rank-bm25). Falling back to vector-only retrieval."
                )

        #  Cohere （）
        self.enable_reranker = enable_reranker and COHERE_AVAILABLE
        self.cohere_client: Optional[Any] = None

        if enable_reranker:
            if COHERE_AVAILABLE:
                if cohere_api_key:
                    try:
                        self.cohere_client = cohere.Client(cohere_api_key)
                        self.logger.info("✅ Cohere reranker enabled")
                    except Exception as e:
                        self.logger.warning(
                            f"⚠️  Failed to initialize Cohere client: {e}. Reranking disabled."
                        )
                        self.enable_reranker = False
                else:
                    self.logger.warning(
                        "⚠️  Cohere API key not provided. Reranking disabled."
                    )
                    self.enable_reranker = False
            else:
                self.logger.warning(
                    "⚠️  Cohere not available (install: pip install cohere). Reranking disabled."
                )

        #  NLTK
        try:
            sent_tokenize("test")
        except LookupError:
            self.logger.info("Downloading NLTK punkt tokenizer...")
            nltk.download("punkt_tab", quiet=True)
            nltk.download("punkt", quiet=True)

        #
        self._log_configuration()

    def _log_configuration(self):
        """"""
        config = {
            "Vector Search": "✅ Enabled",
            "BM25 Keyword Search": "✅ Enabled" if self.enable_bm25 else "❌ Disabled",
            "Cohere Reranking": "✅ Enabled" if self.enable_reranker else "❌ Disabled",
            "Chunk Size": f"{self.chunk_size} chars",
        }
        self.logger.info("=== RAG System Configuration ===")
        for key, value in config.items():
            self.logger.info(f"  {key}: {value}")
        self.logger.info("=" * 35)

    def semantic_chunk_text(self, text: str) -> List[str]:
        """
         -

        :
        1. （、# 、）
        2. （）
        3. （）

        Args:
            text:

        Returns:
            List[str]:
        """
        chunks = []

        # 1.
        section_pattern = r"\n(?=(?:\d+\.|\#{1,3}\s|[A-Z][A-Z\s]{3,})\s)"
        sections = re.split(section_pattern, text)

        for section in sections:
            # 2.
            paragraphs = section.split("\n\n")

            current_chunk = ""
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue

                #  chunk_size
                if len(current_chunk) + len(para) + 2 <= self.chunk_size:
                    current_chunk += para + "\n\n"
                else:
                    #  chunk
                    if current_chunk:
                        chunks.append(current_chunk.strip())

                    #  chunk_size，
                    if len(para) > self.chunk_size:
                        sentences = sent_tokenize(para)
                        sentence_chunk = ""
                        for sent in sentences:
                            if len(sentence_chunk) + len(sent) + 1 <= self.chunk_size:
                                sentence_chunk += sent + " "
                            else:
                                if sentence_chunk:
                                    chunks.append(sentence_chunk.strip())
                                sentence_chunk = sent + " "
                        if sentence_chunk:
                            current_chunk = sentence_chunk
                    else:
                        current_chunk = para + "\n\n"

            #  chunk
            if current_chunk:
                chunks.append(current_chunk.strip())

        self.logger.info(
            f"📄 Text chunked into {len(chunks)} semantic segments (avg {sum(len(c) for c in chunks) // max(len(chunks), 1)} chars/chunk)"
        )
        return chunks

    def index_paper(
        self, paper_text: str, paper_id: str, metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """
         BM25

        Args:
            paper_text:
            paper_id:
            metadata:

        Returns:
            int:
        """
        self.logger.info(f"📚 Indexing paper: {paper_id}")

        # 1.
        chunks = self.semantic_chunk_text(paper_text)

        # 2.
        indexed_count = 0
        vector_records = []

        for i, chunk in enumerate(chunks):
            try:
                #
                embedding = self.embedding_model.embed(chunk)

                #
                chunk_metadata = {
                    "text": chunk,
                    "paper_id": paper_id,
                    "chunk_index": i,
                    "chunk_length": len(chunk),
                    **(metadata or {}),
                }

                #  VectorRecord
                record = VectorRecord(
                    id=f"{paper_id}_chunk_{i}", vector=embedding, payload=chunk_metadata
                )

                vector_records.append(record)

                #  BM25
                if self.enable_bm25:
                    self.bm25_corpus.append(chunk)
                    self.bm25_metadata.append(chunk_metadata)

                indexed_count += 1

            except Exception as e:
                self.logger.warning(f"⚠️  Failed to create record for chunk {i}: {e}")
                continue

        # 3.
        if vector_records:
            try:
                self.vector_db.add(vector_records)
            except Exception as e:
                self.logger.error(f"❌ Failed to add records to vector database: {e}")
                raise

        # 4.  BM25
        if self.enable_bm25 and self.bm25_corpus:
            try:
                # （， jieba）
                tokenized_corpus = [doc.lower().split() for doc in self.bm25_corpus]
                self.bm25_index = BM25Okapi(tokenized_corpus)
                self.logger.info(
                    f"✅ BM25 index built with {len(self.bm25_corpus)} documents"
                )
            except Exception as e:
                self.logger.warning(f"⚠️  Failed to build BM25 index: {e}")

        self.logger.info(
            f"✅ Successfully indexed {indexed_count}/{len(chunks)} chunks"
        )
        return indexed_count

    def _vector_search(
        self, query: str, top_k: int = 10, paper_id: Optional[str] = None
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """


        Returns:
            List[Tuple[text, score, metadata]]
        """
        try:
            #
            query_embedding = self.embedding_model.embed(query)

            #
            query_obj = VectorDBQuery(
                query_vector=query_embedding,
                top_k=top_k * 2 if paper_id else top_k,  # ，
            )

            #
            query_results = self.vector_db.query(query_obj)

            #
            results = []
            for result in query_results:
                payload = result.record.payload or {}

                #  paper_id，
                if paper_id and payload.get("paper_id") != paper_id:
                    continue

                results.append((payload.get("text", ""), result.similarity, payload))

            return results[:top_k]

        except Exception as e:
            self.logger.error(f"❌ Vector search failed: {e}")
            return []

    def _bm25_search(
        self, query: str, top_k: int = 10, paper_id: Optional[str] = None
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        BM25

        Returns:
            List[Tuple[text, score, metadata]]
        """
        if not self.enable_bm25 or self.bm25_index is None:
            return []

        try:
            #
            tokenized_query = query.lower().split()

            # BM25
            scores = self.bm25_index.get_scores(tokenized_query)

            #  top_k
            top_indices = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )[: top_k * 2]

            #
            results = []
            for idx in top_indices:
                if idx >= len(self.bm25_corpus):
                    continue

                metadata = self.bm25_metadata[idx]

                #  paper_id，
                if paper_id and metadata.get("paper_id") != paper_id:
                    continue

                results.append((self.bm25_corpus[idx], float(scores[idx]), metadata))

            return results[:top_k]

        except Exception as e:
            self.logger.warning(f"⚠️  BM25 search failed: {e}")
            return []

    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Tuple[str, float, Dict]],
        bm25_results: List[Tuple[str, float, Dict]],
        k: int = 60,
    ) -> List[Tuple[str, float, Dict]]:
        """
        Reciprocal Rank Fusion (RRF)

        : RRF(d) = Σ 1 / (k + rank_i(d))

        Args:
            vector_results:
            bm25_results: BM25
            k: RRF （ 60）

        Returns:

        """
        # ID（chunk_index）
        doc_scores = {}
        doc_content = {}

        #
        for rank, (text, score, metadata) in enumerate(vector_results):
            doc_id = metadata.get("chunk_index", f"vec_{rank}")
            rrf_score = 1.0 / (k + rank)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score
            doc_content[doc_id] = (text, metadata)

        #  BM25
        for rank, (text, score, metadata) in enumerate(bm25_results):
            doc_id = metadata.get("chunk_index", f"bm25_{rank}")
            rrf_score = 1.0 / (k + rank)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score
            doc_content[doc_id] = (text, metadata)

        #  RRF
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        #
        fused_results = []
        for doc_id, rrf_score in sorted_docs:
            if doc_id in doc_content:
                text, metadata = doc_content[doc_id]
                fused_results.append((text, rrf_score, metadata))

        return fused_results

    def _rerank(
        self, query: str, documents: List[Tuple[str, float, Dict]], top_k: int = 5
    ) -> List[Tuple[str, float, Dict]]:
        """
         Cohere Rerank API

        Args:
            query:
            documents:
            top_k:

        Returns:

        """
        if not self.enable_reranker or self.cohere_client is None:
            return documents[:top_k]

        try:
            #
            texts = [doc[0] for doc in documents]

            #  Cohere Rerank API
            response = self.cohere_client.rerank(
                model="rerank-multilingual-v2.0",
                query=query,
                documents=texts,
                top_n=top_k,
            )

            #
            reranked = []
            for result in response.results:
                idx = result.index
                reranked.append(
                    (
                        documents[idx][0],  # text
                        result.relevance_score,  # Cohere
                        documents[idx][2],  # metadata
                    )
                )

            self.logger.info(f"🔄 Reranked {len(documents)} → {len(reranked)} results")
            return reranked

        except Exception as e:
            self.logger.warning(
                f"⚠️  Reranking failed: {e}. Returning original results."
            )
            return documents[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 5,
        paper_id: Optional[str] = None,
        use_hybrid: bool = True,
        use_reranking: bool = True,
    ) -> List[Dict[str, Any]]:
        """
         +

        :
        1.  use_hybrid=True  BM25 :  + BM25 + RRF
        2. :
        3.  use_reranking=True  Cohere :

        Args:
            query:
            top_k:
            paper_id: ，
            use_hybrid:
            use_reranking:

        Returns:
            List[Dict]:
        """
        self.logger.info(f"🔍 Searching: '{query[:50]}...' (top_k={top_k})")

        # 1.
        vector_results = self._vector_search(query, top_k=top_k * 2, paper_id=paper_id)

        # 2. （）
        if use_hybrid and self.enable_bm25:
            bm25_results = self._bm25_search(query, top_k=top_k * 2, paper_id=paper_id)

            if bm25_results:
                # RRF
                fused_results = self._reciprocal_rank_fusion(
                    vector_results, bm25_results, k=60
                )
                self.logger.info(
                    f"✅ Hybrid search: {len(vector_results)} vector + {len(bm25_results)} BM25 → {len(fused_results)} fused"
                )
            else:
                fused_results = vector_results
        else:
            fused_results = vector_results

        # 3. （）
        if use_reranking and self.enable_reranker:
            reranked = self._rerank(query, fused_results, top_k=top_k)
        else:
            reranked = fused_results[:top_k]

        # 4.
        formatted_results = []
        for text, score, metadata in reranked:
            formatted_results.append(
                {"text": text, "score": score, "metadata": metadata}
            )

        self.logger.info(f"✅ Retrieved {len(formatted_results)} results")
        return formatted_results

    def get_context_for_scene(
        self, scene_description: str, paper_id: str, top_k: int = 3
    ) -> str:
        """
        （）

        Args:
            scene_description:
            paper_id: ID
            top_k:

        Returns:
            str:
        """
        results = self.search(
            query=scene_description,
            top_k=top_k,
            paper_id=paper_id,
            use_hybrid=True,
            use_reranking=self.enable_reranker,
        )

        if not results:
            return ""

        #
        context_parts = []
        for i, result in enumerate(results):
            context_parts.append(
                f"[ {i + 1}] (: {result['score']:.3f}):\n{result['text']}\n"
            )

        return "\n".join(context_parts)

    def clear_paper(self, paper_id: str):
        """"""
        try:
            #
            ids_to_delete = [f"{paper_id}_chunk_{i}" for i in range(1000)]
            self.vector_db.delete(ids=ids_to_delete)

            #  BM25
            if self.enable_bm25:
                #  chunks
                new_corpus = []
                new_metadata = []
                for i, meta in enumerate(self.bm25_metadata):
                    if meta.get("paper_id") != paper_id:
                        new_corpus.append(self.bm25_corpus[i])
                        new_metadata.append(meta)

                self.bm25_corpus = new_corpus
                self.bm25_metadata = new_metadata

                #  BM25
                if self.bm25_corpus:
                    tokenized_corpus = [doc.lower().split() for doc in self.bm25_corpus]
                    self.bm25_index = BM25Okapi(tokenized_corpus)

            self.logger.info(f"🗑️  Cleared index for paper: {paper_id}")

        except Exception as e:
            self.logger.warning(f"⚠️  Failed to clear paper index: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """"""
        return {
            "total_chunks": len(self.bm25_corpus) if self.enable_bm25 else "N/A",
            "vector_db_size": "N/A",  # ChromaStorage
            "bm25_enabled": self.enable_bm25,
            "reranker_enabled": self.enable_reranker,
            "chunk_size": self.chunk_size,
        }
