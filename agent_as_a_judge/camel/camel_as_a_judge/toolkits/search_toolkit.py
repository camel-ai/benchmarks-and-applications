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
Code search toolkit for CAMEL-based Agent-as-a-Judge.

Provides semantic search, BM25, and fuzzy search capabilities for code and text.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import spacy
from rapidfuzz import fuzz
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util

from camel.toolkits import FunctionTool


logger = logging.getLogger(__name__)


class CodeSearchToolkit:
    """Toolkit for searching code and text using various methods."""

    def __init__(self, workspace_path: Optional[str] = None):
        self.workspace_path = Path(workspace_path) if workspace_path else None
        self.embedding_model = None
        self.spacy_nlp = None
        self.bm25 = None
        self.corpus = None
        self.file_contents = {}
        self.embeddings = None

    def _ensure_embedding_model(self):
        """Lazy load the embedding model."""
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    def _ensure_spacy(self):
        """Lazy load spacy model."""
        if self.spacy_nlp is None:
            try:
                self.spacy_nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.warning("Spacy model not found. Using basic tokenization.")
                self.spacy_nlp = None

    def index_workspace(self, workspace_path: str) -> str:
        """
        Index a workspace for searching.

        Args:
            workspace_path: Path to the workspace directory

        Returns:
            Status message about indexing
        """
        self.workspace_path = Path(workspace_path)
        self.file_contents = {}

        if not self.workspace_path.exists():
            return f"Error: Workspace {workspace_path} does not exist."

        # Index all code files
        code_extensions = {
            ".py",
            ".js",
            ".ts",
            ".java",
            ".cpp",
            ".c",
            ".go",
            ".rs",
            ".md",
            ".txt",
        }
        indexed_files = 0

        for file_path in self.workspace_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in code_extensions:
                if any(part.startswith(".") for part in file_path.parts):
                    continue
                if any(
                    part in ["__pycache__", "node_modules", "venv", "env"]
                    for part in file_path.parts
                ):
                    continue

                try:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                        self.file_contents[str(file_path)] = content
                        indexed_files += 1
                except Exception as e:
                    logger.warning(f"Could not read {file_path}: {e}")

        # Reset search indices
        self.bm25 = None
        self.embeddings = None

        return f"Indexed {indexed_files} files from {workspace_path}"

    def semantic_search(self, query: str, top_k: int = 5) -> str:
        """
        Perform semantic search over indexed files.

        Args:
            query: The search query
            top_k: Number of results to return

        Returns:
            Search results as a formatted string
        """
        if not self.file_contents:
            return "Error: No files indexed. Please run index_workspace first."

        self._ensure_embedding_model()

        # Build embeddings if not cached
        if self.embeddings is None:
            file_paths = list(self.file_contents.keys())
            contents = list(self.file_contents.values())
            self.embeddings = self.embedding_model.encode(
                contents, convert_to_tensor=True
            )
            self._indexed_paths = file_paths

        # Search
        query_embedding = self.embedding_model.encode(query, convert_to_tensor=True)
        similarities = util.pytorch_cos_sim(query_embedding, self.embeddings)[0]
        top_indices = similarities.topk(k=min(top_k, len(self._indexed_paths)))[1]

        results = []
        for idx in top_indices:
            file_path = self._indexed_paths[idx]
            score = similarities[idx].item()
            content_preview = self.file_contents[file_path][:500]
            results.append(
                f"File: {file_path}\nScore: {score:.4f}\nPreview:\n{content_preview}\n---"
            )

        return "\n\n".join(results) if results else "No results found."

    def keyword_search(self, query: str, top_k: int = 5) -> str:
        """
        Perform BM25 keyword search over indexed files.

        Args:
            query: The search query
            top_k: Number of results to return

        Returns:
            Search results as a formatted string
        """
        if not self.file_contents:
            return "Error: No files indexed. Please run index_workspace first."

        self._ensure_spacy()

        # Build BM25 index if not cached
        if self.bm25 is None:
            file_paths = list(self.file_contents.keys())
            contents = list(self.file_contents.values())

            # Tokenize
            if self.spacy_nlp:
                self.corpus = [
                    [
                        token.text.lower()
                        for token in self.spacy_nlp(content)
                        if not token.is_stop and not token.is_punct
                    ]
                    for content in contents
                ]
            else:
                self.corpus = [content.lower().split() for content in contents]

            self.bm25 = BM25Okapi(self.corpus)
            self._bm25_paths = file_paths

        # Search
        if self.spacy_nlp:
            tokenized_query = [
                token.text.lower()
                for token in self.spacy_nlp(query)
                if not token.is_stop and not token.is_punct
            ]
        else:
            tokenized_query = query.lower().split()

        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                file_path = self._bm25_paths[idx]
                content_preview = self.file_contents[file_path][:500]
                results.append(
                    f"File: {file_path}\nScore: {scores[idx]:.4f}\nPreview:\n{content_preview}\n---"
                )

        return "\n\n".join(results) if results else "No results found."

    def fuzzy_search(self, query: str, threshold: int = 70) -> str:
        """
        Perform fuzzy search over indexed files.

        Args:
            query: The search query
            threshold: Minimum similarity threshold (0-100)

        Returns:
            Search results as a formatted string
        """
        if not self.file_contents:
            return "Error: No files indexed. Please run index_workspace first."

        results = []
        for file_path, content in self.file_contents.items():
            score = fuzz.partial_ratio(query.lower(), content.lower())
            if score >= threshold:
                content_preview = content[:500]
                results.append(
                    {"file_path": file_path, "score": score, "preview": content_preview}
                )

        # Sort by score
        results.sort(key=lambda x: x["score"], reverse=True)

        formatted = []
        for r in results[:5]:
            formatted.append(
                f"File: {r['file_path']}\nScore: {r['score']}\nPreview:\n{r['preview']}\n---"
            )

        return "\n\n".join(formatted) if formatted else "No results found."

    def get_tools(self) -> List[FunctionTool]:
        """Get the list of search tools."""
        return [
            FunctionTool(self.index_workspace),
            FunctionTool(self.semantic_search),
            FunctionTool(self.keyword_search),
            FunctionTool(self.fuzzy_search),
        ]


class TrajectorySearchToolkit:
    """Toolkit for searching and analyzing execution trajectories."""

    def __init__(self, trajectory_file: Optional[str] = None):
        self.trajectory_file = Path(trajectory_file) if trajectory_file else None
        self.trajectory_data = []
        self.processed_data = []
        self.embedding_model = None
        self.embeddings = None

    def load_trajectory(self, trajectory_file: str) -> str:
        """
        Load trajectory data from a JSON file.

        Args:
            trajectory_file: Path to the trajectory JSON file

        Returns:
            Status message about loading
        """
        self.trajectory_file = Path(trajectory_file)

        if not self.trajectory_file.exists():
            return f"Error: Trajectory file {trajectory_file} does not exist."

        try:
            with open(self.trajectory_file, "r", encoding="utf-8") as f:
                self.trajectory_data = json.load(f)
        except json.JSONDecodeError as e:
            return f"Error: Could not parse trajectory file: {e}"

        # Process trajectory data
        self.processed_data = []
        for entry in self.trajectory_data:
            content_parts = []

            step = entry.get("step")
            if step is not None:
                content_parts.append(f"Step: {step}")

            user_message = entry.get("user_message", "")
            if user_message:
                content_parts.append(f"User Message: {user_message[:300]}")

            agent_info = entry.get("agent", {})
            if agent_info:
                content_parts.append(
                    f"Agent: {agent_info.get('agent_name', 'Unknown')}"
                )
                action = agent_info.get("action") or ""
                thought = agent_info.get("thought") or ""
                content_parts.append(f"Action: {action[:100]}")
                content_parts.append(f"Thought: {thought[:200]}")

            environment = entry.get("environment", "")
            if environment:
                content_parts.append(f"Environment: {environment[:200]}")

            self.processed_data.append(
                {"content": "\n".join(content_parts), "step": step, "raw": entry}
            )

        # Reset embeddings
        self.embeddings = None

        return f"Loaded {len(self.trajectory_data)} trajectory entries."

    def search_trajectory(self, query: str, top_k: int = 5) -> str:
        """
        Search trajectory data using semantic search.

        Args:
            query: The search query
            top_k: Number of results to return

        Returns:
            Relevant trajectory entries
        """
        if not self.processed_data:
            return "Error: No trajectory data loaded. Please run load_trajectory first."

        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

        if self.embeddings is None:
            contents = [entry["content"] for entry in self.processed_data]
            self.embeddings = self.embedding_model.encode(
                contents, convert_to_tensor=True
            )

        query_embedding = self.embedding_model.encode(query, convert_to_tensor=True)
        similarities = util.pytorch_cos_sim(query_embedding, self.embeddings)[0]
        top_indices = similarities.topk(k=min(top_k, len(self.processed_data)))[1]

        results = []
        for idx in top_indices:
            entry = self.processed_data[idx]
            score = similarities[idx].item()
            results.append(
                f"Step {entry.get('step', 'N/A')} (Score: {score:.4f}):\n{entry['content']}\n---"
            )

        return (
            "\n\n".join(results) if results else "No relevant trajectory entries found."
        )

    def get_tools(self) -> List[FunctionTool]:
        """Get the list of trajectory search tools."""
        return [
            FunctionTool(self.load_trajectory),
            FunctionTool(self.search_trajectory),
        ]
