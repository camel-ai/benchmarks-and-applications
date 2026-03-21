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
RAG 系统实现
基于 Chroma 向量数据库和语义分段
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
    论文内容的 RAG 系统

    使用 Chroma 向量数据库存储论文内容分段，
    支持基于语义的检索。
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
        初始化 RAG 系统

        Args:
            embedding_model_type: 嵌入模型类型，支持：
                - "sentence-transformers": 本地模型（推荐，免费）
                - "openai-compatible": OpenAI兼容API
            embedding_model_name: 嵌入模型名称
                - sentence-transformers: "all-MiniLM-L6-v2", "paraphrase-multilingual-MiniLM-L12-v2"等
                - openai-compatible: API提供的模型名称
            embedding_api_key: API 密钥（仅API模式需要）
            embedding_base_url: API 基础URL（仅API模式需要）
            chunk_size: 分段大小（字符数）
            storage_path: 向量数据库存储路径
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.chunk_size = chunk_size
        self.storage_path = storage_path or Path("memory/vector_db")
        self.storage_path.mkdir(parents=True, exist_ok=True)

        # 初始化嵌入模型
        try:
            if embedding_model_type == "sentence-transformers":
                # 使用本地 Sentence-Transformers 模型（推荐）
                self.embedding_model = SentenceTransformerEncoder(
                    model_name=embedding_model_name
                )
                vector_dim = 384  # all-MiniLM-L6-v2 的维度
                self.logger.info(
                    f"Local embedding model initialized: {embedding_model_name}"
                )

            elif embedding_model_type == "openai-compatible":
                # 使用 OpenAI 兼容 API
                self.embedding_model = OpenAICompatibleEmbedding(
                    model_type=embedding_model_name,
                    api_key=embedding_api_key,
                    url=embedding_base_url,
                )
                # 设置正确的向量维度
                if "text-embedding-3-large" in embedding_model_name:
                    vector_dim = 3072  # text-embedding-3-large 的维度
                elif "text-embedding-3-small" in embedding_model_name:
                    vector_dim = 1536  # text-embedding-3-small 的维度
                elif "text-embedding-ada-002" in embedding_model_name:
                    vector_dim = 1536  # text-embedding-ada-002 的维度
                else:
                    vector_dim = 1536  # 默认维度，兼容其他模型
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

        # 初始化向量数据库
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

        # 确保 NLTK 数据可用
        try:
            sent_tokenize("test")
        except LookupError:
            self.logger.info("Downloading NLTK punkt_tab tokenizer...")
            nltk.download("punkt_tab", quiet=True)
            # 也下载旧版本的 punkt 以兼容
            try:
                nltk.download("punkt", quiet=True)
            except Exception:
                pass

    def semantic_chunk_text(self, text: str) -> List[str]:
        """
        按语义分段文本（基于句子边界）

        Args:
            text: 要分段的文本

        Returns:
            List[str]: 分段后的文本列表
        """
        # 使用 NLTK 按句子分割
        sentences = sent_tokenize(text)

        chunks = []
        current_chunk = ""

        for sent in sentences:
            # 如果加上这句话不超过 chunk_size，就加入当前 chunk
            if len(current_chunk) + len(sent) + 1 < self.chunk_size:
                current_chunk += sent + " "
            else:
                # 否则保存当前 chunk，开始新的 chunk
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sent + " "

        # 添加最后一个 chunk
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
        将论文内容索引到向量数据库

        Args:
            paper_text: 论文文本内容
            paper_id: 论文唯一标识符
            metadata: 额外的元数据（可选）

        Returns:
            int: 索引的分段数量
        """
        self.logger.info(f"Indexing paper: {paper_id}")

        # 1. 分段
        chunks = self.semantic_chunk_text(paper_text)

        # 2. 为每个分段生成嵌入并存储
        indexed_count = 0
        records = []

        for i, chunk in enumerate(chunks):
            try:
                # 生成嵌入
                embedding = self.embedding_model.embed(chunk)

                # 创建 VectorRecord
                # 注意：VectorRecord 只有 id, vector, payload 三个字段
                # 所有数据（包括文本和元数据）都放在 payload 中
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

        # 批量添加到向量数据库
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
        基于查询检索相关内容

        Args:
            query: 查询文本
            top_k: 返回的最相关结果数量
            paper_id: 如果指定，只在特定论文中检索

        Returns:
            List[Dict]: 检索结果列表，每个结果包含：
                - text: 文本内容
                - score: 相似度分数
                - metadata: 元数据
        """
        try:
            # 生成查询的嵌入
            query_embedding = self.embedding_model.embed(query)

            # 构建查询对象
            from camel.storages.vectordb_storages import VectorDBQuery

            query_obj = VectorDBQuery(
                query_vector=query_embedding,
                top_k=top_k,
            )

            # 检索（返回 List[VectorDBQueryResult]）
            query_results = self.vector_db.query(query_obj)

            # 格式化结果
            formatted_results = []
            for result in query_results:
                # VectorDBQueryResult 包含: record (VectorRecord), similarity (float)
                # VectorRecord 包含: id, vector, payload
                payload = result.record.payload or {}
                formatted_results.append(
                    {
                        "text": payload.get("text", ""),
                        "score": result.similarity,
                        "metadata": payload,  # payload 就包含所有元数据
                    }
                )

            # 如果指定了 paper_id，过滤结果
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
        为场景获取相关的论文上下文

        Args:
            scene_description: 场景描述（用于查询）
            paper_id: 论文ID
            top_k: 检索数量

        Returns:
            str: 合并后的上下文文本
        """
        results = self.search(query=scene_description, top_k=top_k, paper_id=paper_id)

        if not results:
            return ""

        # 合并检索结果
        context_parts = []
        for i, result in enumerate(results):
            context_parts.append(f"[相关内容 {i + 1}]:\n{result['text']}\n")

        return "\n".join(context_parts)

    def clear_paper(self, paper_id: str):
        """
        清除特定论文的索引

        Args:
            paper_id: 论文ID
        """
        try:
            # 获取所有该论文的chunk IDs并删除
            # 注意：Chroma可能不支持按metadata批量删除，需要逐个删除
            ids_to_delete = [
                f"{paper_id}_chunk_{i}" for i in range(1000)
            ]  # 假设最多1000个chunks
            self.vector_db.delete(ids=ids_to_delete)
            self.logger.info(f"Cleared index for paper: {paper_id}")
        except Exception as e:
            self.logger.warning(f"Failed to clear paper index: {e}")

    def get_paper_summary(self, paper_id: str, num_chunks: int = 5) -> str:
        """
        获取论文摘要（前N个分段）

        Args:
            paper_id: 论文ID
            num_chunks: 返回的分段数量

        Returns:
            str: 摘要文本
        """
        try:
            # 直接获取前N个chunk（按ID顺序）
            chunk_texts = []
            for i in range(num_chunks):
                chunk_id = f"{paper_id}_chunk_{i}"
                try:
                    # 尝试获取该chunk
                    result = self.vector_db.get([chunk_id])
                    if result and result.records:
                        chunk_texts.append(result.records[0].payload.get("text", ""))
                except Exception:
                    break  # 如果获取失败，说明没有更多chunks

            return "\n\n".join(chunk_texts)

        except Exception as e:
            self.logger.error(f"Failed to get paper summary: {e}")
            return ""
