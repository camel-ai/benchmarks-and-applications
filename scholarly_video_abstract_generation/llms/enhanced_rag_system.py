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
增强的 RAG 系统实现 - 基于 CAMEL 技术报告

核心改进:
1. HybridRetriever: 向量检索 + BM25 关键词匹配 + RRF 融合
2. 语义分段优化: 按段落/章节切分，保持上下文完整性
3. 重排序器: 使用 Cohere Rerank API 提升 Top-K 精度（可选）
4. 自动降级: 如果 BM25/Reranker 不可用，自动降级到纯向量检索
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

# BM25 检索器（可选依赖）
try:
    from rank_bm25 import BM25Okapi

    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False

# Cohere 重排序器（可选依赖）
try:
    import cohere

    COHERE_AVAILABLE = True
except ImportError:
    COHERE_AVAILABLE = False


class EnhancedPaperRAGSystem:
    """
    增强的论文 RAG 系统

    特性:
    - 混合检索 (Hybrid Retrieval): 向量 + BM25 + RRF 融合
    - 语义分段 (Semantic Chunking): 按段落/章节切分
    - 重排序 (Reranking): Cohere Rerank API (可选)
    - 自动降级: 缺少依赖时自动降级到基础功能
    """

    def __init__(
        self,
        embedding_model_type: str = "sentence-transformers",
        embedding_model_name: str = "all-MiniLM-L6-v2",
        embedding_api_key: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        chunk_size: int = 500,  # 减小 chunk_size 以保持语义完整性
        storage_path: Optional[Path] = None,
        enable_bm25: bool = True,
        enable_reranker: bool = False,
        cohere_api_key: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化增强 RAG 系统

        Args:
            embedding_model_type: 嵌入模型类型
            embedding_model_name: 嵌入模型名称
            embedding_api_key: API 密钥（仅API模式）
            embedding_base_url: API 基础URL（仅API模式）
            chunk_size: 分段大小（字符数）
            storage_path: 向量数据库存储路径
            enable_bm25: 是否启用 BM25 关键词检索
            enable_reranker: 是否启用 Cohere 重排序
            cohere_api_key: Cohere API Key（启用重排序时需要）
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.chunk_size = chunk_size
        self.storage_path = storage_path or Path("memory/vector_db_enhanced")
        self.storage_path.mkdir(parents=True, exist_ok=True)

        # 初始化嵌入模型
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
                # 设置向量维度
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

        # 初始化向量数据库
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

        # 初始化 BM25 检索器（可选）
        self.enable_bm25 = enable_bm25 and BM25_AVAILABLE
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_corpus: List[str] = []  # 存储原始文本
        self.bm25_metadata: List[Dict[str, Any]] = []  # 存储元数据

        if enable_bm25:
            if BM25_AVAILABLE:
                self.logger.info("✅ BM25 keyword retrieval enabled")
            else:
                self.logger.warning(
                    "⚠️  BM25 not available (install: pip install rank-bm25). Falling back to vector-only retrieval."
                )

        # 初始化 Cohere 重排序器（可选）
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

        # 确保 NLTK 数据可用
        try:
            sent_tokenize("test")
        except LookupError:
            self.logger.info("Downloading NLTK punkt tokenizer...")
            nltk.download("punkt_tab", quiet=True)
            nltk.download("punkt", quiet=True)

        # 打印配置总结
        self._log_configuration()

    def _log_configuration(self):
        """打印当前配置"""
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
        增强的语义分段 - 按段落和章节切分

        优先级:
        1. 检测章节标题（数字编号、# 标题、大写标题）
        2. 按段落分段（双换行）
        3. 按句子分段（如果段落过长）

        Args:
            text: 要分段的文本

        Returns:
            List[str]: 分段后的文本列表
        """
        chunks = []

        # 1. 尝试按章节分段
        section_pattern = r"\n(?=(?:\d+\.|\#{1,3}\s|[A-Z][A-Z\s]{3,})\s)"
        sections = re.split(section_pattern, text)

        for section in sections:
            # 2. 在章节内按段落分段
            paragraphs = section.split("\n\n")

            current_chunk = ""
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue

                # 如果加上这段不超过 chunk_size
                if len(current_chunk) + len(para) + 2 <= self.chunk_size:
                    current_chunk += para + "\n\n"
                else:
                    # 保存当前 chunk
                    if current_chunk:
                        chunks.append(current_chunk.strip())

                    # 如果单个段落超过 chunk_size，按句子切分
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

            # 添加剩余的 chunk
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
        将论文内容索引到向量数据库和 BM25 索引

        Args:
            paper_text: 论文文本内容
            paper_id: 论文唯一标识符
            metadata: 额外的元数据

        Returns:
            int: 索引的分段数量
        """
        self.logger.info(f"📚 Indexing paper: {paper_id}")

        # 1. 语义分段
        chunks = self.semantic_chunk_text(paper_text)

        # 2. 为每个分段生成嵌入并存储到向量数据库
        indexed_count = 0
        vector_records = []

        for i, chunk in enumerate(chunks):
            try:
                # 生成向量嵌入
                embedding = self.embedding_model.embed(chunk)

                # 创建元数据
                chunk_metadata = {
                    "text": chunk,
                    "paper_id": paper_id,
                    "chunk_index": i,
                    "chunk_length": len(chunk),
                    **(metadata or {}),
                }

                # 创建 VectorRecord
                record = VectorRecord(
                    id=f"{paper_id}_chunk_{i}", vector=embedding, payload=chunk_metadata
                )

                vector_records.append(record)

                # 同时添加到 BM25 索引
                if self.enable_bm25:
                    self.bm25_corpus.append(chunk)
                    self.bm25_metadata.append(chunk_metadata)

                indexed_count += 1

            except Exception as e:
                self.logger.warning(f"⚠️  Failed to create record for chunk {i}: {e}")
                continue

        # 3. 批量添加到向量数据库
        if vector_records:
            try:
                self.vector_db.add(vector_records)
            except Exception as e:
                self.logger.error(f"❌ Failed to add records to vector database: {e}")
                raise

        # 4. 重建 BM25 索引
        if self.enable_bm25 and self.bm25_corpus:
            try:
                # 分词（简单按空格分词，中文可使用 jieba）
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
        纯向量检索

        Returns:
            List[Tuple[text, score, metadata]]
        """
        try:
            # 生成查询嵌入
            query_embedding = self.embedding_model.embed(query)

            # 构建查询对象
            query_obj = VectorDBQuery(
                query_vector=query_embedding,
                top_k=top_k * 2 if paper_id else top_k,  # 如果需要过滤，多检索一些
            )

            # 执行检索
            query_results = self.vector_db.query(query_obj)

            # 格式化结果
            results = []
            for result in query_results:
                payload = result.record.payload or {}

                # 如果指定了 paper_id，过滤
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
        BM25 关键词检索

        Returns:
            List[Tuple[text, score, metadata]]
        """
        if not self.enable_bm25 or self.bm25_index is None:
            return []

        try:
            # 查询分词
            tokenized_query = query.lower().split()

            # BM25 评分
            scores = self.bm25_index.get_scores(tokenized_query)

            # 获取 top_k 结果
            top_indices = sorted(
                range(len(scores)), key=lambda i: scores[i], reverse=True
            )[: top_k * 2]

            # 格式化结果
            results = []
            for idx in top_indices:
                if idx >= len(self.bm25_corpus):
                    continue

                metadata = self.bm25_metadata[idx]

                # 如果指定了 paper_id，过滤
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
        Reciprocal Rank Fusion (RRF) 融合算法

        公式: RRF(d) = Σ 1 / (k + rank_i(d))

        Args:
            vector_results: 向量检索结果
            bm25_results: BM25 检索结果
            k: RRF 常数（通常为 60）

        Returns:
            融合后的结果列表
        """
        # 创建文档ID到内容的映射（使用chunk_index作为唯一标识）
        doc_scores = {}
        doc_content = {}

        # 处理向量检索结果
        for rank, (text, score, metadata) in enumerate(vector_results):
            doc_id = metadata.get("chunk_index", f"vec_{rank}")
            rrf_score = 1.0 / (k + rank)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score
            doc_content[doc_id] = (text, metadata)

        # 处理 BM25 结果
        for rank, (text, score, metadata) in enumerate(bm25_results):
            doc_id = metadata.get("chunk_index", f"bm25_{rank}")
            rrf_score = 1.0 / (k + rank)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score
            doc_content[doc_id] = (text, metadata)

        # 按 RRF 分数排序
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        # 构建最终结果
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
        使用 Cohere Rerank API 重排序

        Args:
            query: 查询文本
            documents: 待重排序的文档列表
            top_k: 返回的结果数量

        Returns:
            重排序后的文档列表
        """
        if not self.enable_reranker or self.cohere_client is None:
            return documents[:top_k]

        try:
            # 提取文本
            texts = [doc[0] for doc in documents]

            # 调用 Cohere Rerank API
            response = self.cohere_client.rerank(
                model="rerank-multilingual-v2.0",
                query=query,
                documents=texts,
                top_n=top_k,
            )

            # 重新组织结果
            reranked = []
            for result in response.results:
                idx = result.index
                reranked.append(
                    (
                        documents[idx][0],  # text
                        result.relevance_score,  # Cohere 的相关性分数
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
        混合检索 + 可选重排序

        检索策略:
        1. 如果 use_hybrid=True 且 BM25 可用: 向量 + BM25 + RRF 融合
        2. 否则: 纯向量检索
        3. 如果 use_reranking=True 且 Cohere 可用: 对结果重排序

        Args:
            query: 查询文本
            top_k: 返回的结果数量
            paper_id: 如果指定，只在特定论文中检索
            use_hybrid: 是否使用混合检索
            use_reranking: 是否使用重排序

        Returns:
            List[Dict]: 检索结果列表
        """
        self.logger.info(f"🔍 Searching: '{query[:50]}...' (top_k={top_k})")

        # 1. 向量检索
        vector_results = self._vector_search(query, top_k=top_k * 2, paper_id=paper_id)

        # 2. 混合检索（如果启用）
        if use_hybrid and self.enable_bm25:
            bm25_results = self._bm25_search(query, top_k=top_k * 2, paper_id=paper_id)

            if bm25_results:
                # RRF 融合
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

        # 3. 重排序（如果启用）
        if use_reranking and self.enable_reranker:
            reranked = self._rerank(query, fused_results, top_k=top_k)
        else:
            reranked = fused_results[:top_k]

        # 4. 格式化输出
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
        为场景获取相关的论文上下文（使用混合检索）

        Args:
            scene_description: 场景描述
            paper_id: 论文ID
            top_k: 检索数量

        Returns:
            str: 合并后的上下文文本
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

        # 合并检索结果
        context_parts = []
        for i, result in enumerate(results):
            context_parts.append(
                f"[相关内容 {i + 1}] (相关度: {result['score']:.3f}):\n{result['text']}\n"
            )

        return "\n".join(context_parts)

    def clear_paper(self, paper_id: str):
        """清除特定论文的索引"""
        try:
            # 清除向量数据库
            ids_to_delete = [f"{paper_id}_chunk_{i}" for i in range(1000)]
            self.vector_db.delete(ids=ids_to_delete)

            # 清除 BM25 索引
            if self.enable_bm25:
                # 移除该论文的所有 chunks
                new_corpus = []
                new_metadata = []
                for i, meta in enumerate(self.bm25_metadata):
                    if meta.get("paper_id") != paper_id:
                        new_corpus.append(self.bm25_corpus[i])
                        new_metadata.append(meta)

                self.bm25_corpus = new_corpus
                self.bm25_metadata = new_metadata

                # 重建 BM25 索引
                if self.bm25_corpus:
                    tokenized_corpus = [doc.lower().split() for doc in self.bm25_corpus]
                    self.bm25_index = BM25Okapi(tokenized_corpus)

            self.logger.info(f"🗑️  Cleared index for paper: {paper_id}")

        except Exception as e:
            self.logger.warning(f"⚠️  Failed to clear paper index: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        return {
            "total_chunks": len(self.bm25_corpus) if self.enable_bm25 else "N/A",
            "vector_db_size": "N/A",  # ChromaStorage 没有直接方法获取
            "bm25_enabled": self.enable_bm25,
            "reranker_enabled": self.enable_reranker,
            "chunk_size": self.chunk_size,
        }
