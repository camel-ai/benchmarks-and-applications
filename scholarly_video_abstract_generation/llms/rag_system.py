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
RAG
 Chroma
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import nltk
from nltk.tokenize import sent_tokenize

from camel.storages.vectordb_storages import ChromaStorage, VectorRecord
from camel.embeddings import (
    OpenAICompatibleEmbedding,
    SentenceTransformerEncoder,
)


class PaperRAGSystem:
    """
     RAG

     Chroma ，
    。
    """

    def __init__(
        self,
        embedding_model_type: str = "sentence-transformers",
        embedding_model_name: str = "all-MiniLM-L6-v2",
        embedding_api_key: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        chunk_size: int = 1000,
        storage_path: Optional[Path] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
         RAG

        Args:
            embedding_model_type: ，：
                - "sentence-transformers": （，）
                - "openai-compatible": OpenAIAPI
            embedding_model_name:
                - sentence-transformers: "all-MiniLM-L6-v2", "paraphrase-multilingual-MiniLM-L12-v2"
                - openai-compatible: API
            embedding_api_key: API （API）
            embedding_base_url: API URL（API）
            chunk_size: （）
            storage_path:
            logger:
        """
        self.logger = logger or logging.getLogger(__name__)
        self.chunk_size = chunk_size
        self.storage_path = storage_path or Path("memory/vector_db")
        self.storage_path.mkdir(parents=True, exist_ok=True)

        #
        try:
            if embedding_model_type == "sentence-transformers":
                #  Sentence-Transformers （）
                self.embedding_model = SentenceTransformerEncoder(
                    model_name=embedding_model_name
                )
                vector_dim = 384  # all-MiniLM-L6-v2
                self.logger.info(
                    f"Local embedding model initialized: {embedding_model_name}"
                )

            elif embedding_model_type == "openai-compatible":
                #  OpenAI  API
                self.embedding_model = OpenAICompatibleEmbedding(
                    model_type=embedding_model_name,
                    api_key=embedding_api_key,
                    url=embedding_base_url,
                )
                #
                if "text-embedding-3-large" in embedding_model_name:
                    vector_dim = 3072  # text-embedding-3-large
                elif "text-embedding-3-small" in embedding_model_name:
                    vector_dim = 1536  # text-embedding-3-small
                elif "text-embedding-ada-002" in embedding_model_name:
                    vector_dim = 1536  # text-embedding-ada-002
                else:
                    vector_dim = 1536  # ，
                self.logger.info(
                    f"API embedding model initialized: {embedding_model_name}"
                )

            else:
                raise ValueError(
                    f"Unsupported embedding_model_type: {embedding_model_type}"
                )

        except Exception as e:
            self.logger.error(f"Failed to initialize embedding model: {e}")
            raise

        #
        try:
            self.vector_db = ChromaStorage(
                vector_dim=vector_dim,
                collection_name="paper_content",
                client_type="persistent",
                path=str(self.storage_path),
            )
            self.logger.info(f"Vector database initialized at: {self.storage_path}")
        except Exception as e:
            self.logger.error(f"Failed to initialize vector database: {e}")
            raise

        #  NLTK
        try:
            sent_tokenize("test")
        except LookupError:
            self.logger.info("Downloading NLTK punkt_tab tokenizer...")
            nltk.download("punkt_tab", quiet=True)
            #  punkt
            try:
                nltk.download("punkt", quiet=True)
            except Exception:
                pass

    def semantic_chunk_text(self, text: str) -> List[str]:
        """
        （）

        Args:
            text:

        Returns:
            List[str]:
        """
        #  NLTK
        sentences = sent_tokenize(text)

        chunks = []
        current_chunk = ""

        for sent in sentences:
            #  chunk_size， chunk
            if len(current_chunk) + len(sent) + 1 < self.chunk_size:
                current_chunk += sent + " "
            else:
                #  chunk， chunk
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sent + " "

        #  chunk
        if current_chunk:
            chunks.append(current_chunk.strip())

        self.logger.info(
            f"Text chunked into {len(chunks)} segments (chunk_size={self.chunk_size})"
        )
        return chunks

    def index_paper(
        self, paper_text: str, paper_id: str, metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """


        Args:
            paper_text:
            paper_id:
            metadata: （）

        Returns:
            int:
        """
        self.logger.info(f"Indexing paper: {paper_id}")

        # 1.
        chunks = self.semantic_chunk_text(paper_text)

        # 2.
        indexed_count = 0
        records = []

        for i, chunk in enumerate(chunks):
            try:
                #
                embedding = self.embedding_model.embed(chunk)

                #  VectorRecord
                # ：VectorRecord  id, vector, payload
                # （） payload
                record = VectorRecord(
                    id=f"{paper_id}_chunk_{i}",
                    vector=embedding,
                    payload={
                        "text": chunk,
                        "paper_id": paper_id,
                        "chunk_index": i,
                        **(metadata or {}),
                    },
                )

                records.append(record)
                indexed_count += 1

            except Exception as e:
                self.logger.warning(f"Failed to create record for chunk {i}: {e}")
                continue

        #
        if records:
            try:
                self.vector_db.add(records)
            except Exception as e:
                self.logger.error(f"Failed to add records to database: {e}")
                raise

        self.logger.info(f"Successfully indexed {indexed_count}/{len(chunks)} chunks")
        return indexed_count

    def search(
        self, query: str, top_k: int = 3, paper_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """


        Args:
            query:
            top_k:
            paper_id: ，

        Returns:
            List[Dict]: ，：
                - text:
                - score:
                - metadata:
        """
        try:
            #
            query_embedding = self.embedding_model.embed(query)

            #
            from camel.storages.vectordb_storages import VectorDBQuery

            query_obj = VectorDBQuery(
                query_vector=query_embedding,
                top_k=top_k,
            )

            # （ List[VectorDBQueryResult]）
            query_results = self.vector_db.query(query_obj)

            #
            formatted_results = []
            for result in query_results:
                # VectorDBQueryResult : record (VectorRecord), similarity (float)
                # VectorRecord : id, vector, payload
                payload = result.record.payload or {}
                formatted_results.append(
                    {
                        "text": payload.get("text", ""),
                        "score": result.similarity,
                        "metadata": payload,  # payload
                    }
                )

            #  paper_id，
            if paper_id:
                formatted_results = [
                    r
                    for r in formatted_results
                    if r["metadata"].get("paper_id") == paper_id
                ][:top_k]

            self.logger.info(f"Retrieved {len(formatted_results)} results for query")
            return formatted_results

        except Exception as e:
            self.logger.error(f"Search failed: {e}")
            import traceback

            traceback.print_exc()
            return []

    def get_context_for_scene(
        self, scene_description: str, paper_id: str, top_k: int = 3
    ) -> str:
        """


        Args:
            scene_description: （）
            paper_id: ID
            top_k:

        Returns:
            str:
        """
        results = self.search(query=scene_description, top_k=top_k, paper_id=paper_id)

        if not results:
            return ""

        #
        context_parts = []
        for i, result in enumerate(results):
            context_parts.append(f"[ {i + 1}]:\n{result['text']}\n")

        return "\n".join(context_parts)

    def clear_paper(self, paper_id: str):
        """


        Args:
            paper_id: ID
        """
        try:
            # chunk IDs
            # ：Chromametadata，
            ids_to_delete = [f"{paper_id}_chunk_{i}" for i in range(1000)]  # 1000chunks
            self.vector_db.delete(ids=ids_to_delete)
            self.logger.info(f"Cleared index for paper: {paper_id}")
        except Exception as e:
            self.logger.warning(f"Failed to clear paper index: {e}")

    def get_paper_summary(self, paper_id: str, num_chunks: int = 5) -> str:
        """
        （N）

        Args:
            paper_id: ID
            num_chunks:

        Returns:
            str:
        """
        try:
            # Nchunk（ID）
            chunk_texts = []
            for i in range(num_chunks):
                chunk_id = f"{paper_id}_chunk_{i}"
                try:
                    # chunk
                    result = self.vector_db.get([chunk_id])
                    if result and result.records:
                        chunk_texts.append(result.records[0].payload.get("text", ""))
                except Exception:
                    break  # ，chunks

            return "\n\n".join(chunk_texts)

        except Exception as e:
            self.logger.error(f"Failed to get paper summary: {e}")
            return ""
