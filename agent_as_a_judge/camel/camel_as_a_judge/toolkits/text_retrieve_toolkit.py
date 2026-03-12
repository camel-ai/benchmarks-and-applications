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
Text Retrieve Toolkit for CAMEL-based Agent-as-a-Judge.

Provides multiple search strategies for trajectory and text data:
- Accurate (exact match)
- Fuzzy (approximate match)
- BM25 (keyword-based ranking)
- Semantic (embedding-based similarity)
- LLM Summary (AI-generated summary)
"""

import io
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

from camel.camel_as_a_judge.utils.truncate import truncate_string
from camel.camel_as_a_judge.agents.prompts.system_prompt_retrieve import (
    get_retrieve_system_prompt,
)
from camel.camel_as_a_judge.agents.prompts.prompt_retrieve import get_retrieve_prompt

logger = logging.getLogger(__name__)
console = Console()


class TextRetrieveToolkit:
    """
    Multi-strategy text search toolkit for trajectories and documents.

    Supports:
    - Accurate search (exact substring match)
    - Fuzzy search (rapidfuzz partial ratio)
    - BM25 search (keyword ranking)
    - Embedding search (semantic similarity)
    - LLM summary (AI-generated analysis)
    """

    def __init__(
        self,
        trajectory_file: Optional[str] = None,
        model=None,
    ):
        """
        Initialize the text retrieve toolkit.

        Args:
            trajectory_file: Optional path to trajectory JSON file
            model: Optional CAMEL model for LLM summary
        """
        self.trajectory_file = Path(trajectory_file) if trajectory_file else None
        self.model = model

        # Data storage
        self.raw_trajectory_data: List[Dict[str, Any]] = []
        self.text_data: List[Dict[str, Any]] = []

        # Lazy-loaded components
        self._spacy_nlp = None
        self._bm25 = None
        self._embedding_model = None
        self._text_embeddings = None
        self._corpus = None

        # Load data if file provided
        if self.trajectory_file and self.trajectory_file.exists():
            self.raw_trajectory_data = self._load_trajectory_data()
            self.text_data = self._process_trajectory_data()

    @property
    def spacy_nlp(self):
        """Lazy-load spaCy model."""
        if self._spacy_nlp is None:
            try:
                import spacy

                self._spacy_nlp = spacy.load("en_core_web_sm")
            except Exception as e:
                logger.warning(f"Failed to load spaCy model: {e}")
                self._spacy_nlp = None
        return self._spacy_nlp

    @property
    def embedding_model(self):
        """Lazy-load sentence transformer model."""
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception as e:
                logger.warning(f"Failed to load embedding model: {e}")
                self._embedding_model = None
        return self._embedding_model

    def _load_trajectory_data(self) -> List[Dict[str, Any]]:
        """Load trajectory data from JSON file."""
        try:
            with open(self.trajectory_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"Failed to load trajectory data: {e}")
            return []

    def _process_trajectory_data(self) -> List[Dict[str, Any]]:
        """Process raw trajectory data into searchable format."""
        processed_data = []

        for entry in self.raw_trajectory_data:
            content_parts = []

            # Extract step number
            step = entry.get("step")
            if step is not None:
                content_parts.append(f"Step: {step}")

            # Extract user message
            user_message = entry.get("user_message", "")
            if user_message:
                truncated_message = truncate_string(user_message, max_tokens=300)
                content_parts.append(f"User Message: {truncated_message}")

            # Extract agent info
            agent_info = entry.get("agent", {})
            agent_name = agent_info.get("agent_name", "Default")
            action = truncate_string(agent_info.get("action", ""), max_tokens=50)
            thought = truncate_string(agent_info.get("thought", ""), max_tokens=100)

            content_parts.append(f"Agent Name: {agent_name}")
            if action:
                content_parts.append(f"Action: {action}")
            if thought:
                content_parts.append(f"Thought: {thought}")

            # Extract environment feedback
            environment = entry.get("environment", "")
            if environment:
                truncated_env = truncate_string(environment, max_tokens=100)
                content_parts.append(f"Environment: {truncated_env}")

            # Create processed entry
            processed_entry = {
                "content": "\n".join(content_parts),
                "title": f"Step {step}" if step is not None else "Untitled",
                "source": "Trajectory Data",
                "step": step,
            }
            processed_data.append(processed_entry)

        return processed_data

    def load_trajectory(self, trajectory_file: str) -> None:
        """
        Load or reload trajectory from file.

        Args:
            trajectory_file: Path to trajectory JSON file
        """
        self.trajectory_file = Path(trajectory_file)
        self.raw_trajectory_data = self._load_trajectory_data()
        self.text_data = self._process_trajectory_data()

        # Reset cached data
        self._bm25 = None
        self._text_embeddings = None
        self._corpus = None

    def add_text_entry(
        self, content: str, title: str = "", source: str = "Custom"
    ) -> None:
        """
        Add a custom text entry for searching.

        Args:
            content: The text content
            title: Optional title for the entry
            source: Source identifier
        """
        self.text_data.append(
            {
                "content": content,
                "title": title or f"Entry {len(self.text_data) + 1}",
                "source": source,
            }
        )
        # Reset cached data
        self._bm25 = None
        self._text_embeddings = None

    def search(
        self, query: str, search_type: str = "embedding", **kwargs
    ) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Search using specified method.

        Args:
            query: Search query
            search_type: One of "accurate", "fuzzy", "bm25", "embedding", "llm_summary"
            **kwargs: Additional arguments for specific search types

        Returns:
            List of matching entries or dict for llm_summary
        """
        if not self.text_data:
            logger.warning("No text data available for search")
            return []

        if search_type == "accurate":
            return self.accurate_search(query=query, **kwargs)
        elif search_type == "fuzzy":
            return self.fuzzy_search(query=query, threshold=kwargs.get("threshold", 70))
        elif search_type == "bm25":
            return self.bm25_search(query=query, top_n=kwargs.get("top_n", 5))
        elif search_type == "embedding":
            return self.embedding_search(query=query, top_n=kwargs.get("top_n", 5))
        elif search_type == "llm_summary":
            return self.llm_summary(criteria=query)
        else:
            raise ValueError(f"Unsupported search_type: {search_type}")

    def accurate_search(self, query: str = None, **kwargs) -> List[Dict[str, Any]]:
        """
        Exact substring match search.

        Args:
            query: Search query
            **kwargs: Field-value pairs to match

        Returns:
            List of matching entries
        """
        results = []
        for text_entry in self.text_data:
            if kwargs:
                match = all(
                    value.lower() in str(text_entry.get(key, "")).lower()
                    for key, value in kwargs.items()
                )
                if match:
                    results.append(text_entry)
            elif query:
                if query.lower() in text_entry.get("content", "").lower():
                    results.append(text_entry)
        return results

    def fuzzy_search(self, query: str, threshold: int = 70) -> List[Dict[str, Any]]:
        """
        Fuzzy string matching search.

        Args:
            query: Search query
            threshold: Minimum similarity threshold (0-100)

        Returns:
            List of matching entries
        """
        try:
            from rapidfuzz import fuzz
        except ImportError:
            logger.error("rapidfuzz not installed. Install with: pip install rapidfuzz")
            return []

        results = []
        for entry in self.text_data:
            score = fuzz.partial_ratio(query.lower(), entry.get("content", "").lower())
            if score >= threshold:
                entry_with_score = entry.copy()
                entry_with_score["fuzzy_score"] = score
                results.append(entry_with_score)

        # Sort by score descending
        results.sort(key=lambda x: x.get("fuzzy_score", 0), reverse=True)
        return results

    def bm25_search(self, query: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """
        BM25 keyword ranking search.

        Args:
            query: Search query
            top_n: Number of top results to return

        Returns:
            List of top matching entries
        """
        if not self.text_data:
            logger.warning("No text data available for BM25 search")
            return []

        if self.spacy_nlp is None:
            logger.warning("spaCy not available. Falling back to simple tokenization.")
            return self._simple_bm25_search(query, top_n)

        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.error("rank_bm25 not installed. Install with: pip install rank-bm25")
            return []

        # Build BM25 index if not exists
        if self._bm25 is None:
            self._corpus = [
                [
                    token.text.lower()
                    for token in self.spacy_nlp(entry.get("content", ""))
                    if not token.is_stop and not token.is_punct
                ]
                for entry in self.text_data
            ]
            self._bm25 = BM25Okapi(self._corpus)

        # Tokenize query
        tokenized_query = [
            token.text.lower()
            for token in self.spacy_nlp(query)
            if not token.is_stop and not token.is_punct
        ]

        # Get scores and top results
        scores = self._bm25.get_scores(tokenized_query)
        top_n_indices = np.argsort(scores)[::-1][:top_n]

        results = []
        for i in top_n_indices:
            entry = self.text_data[i].copy()
            entry["bm25_score"] = float(scores[i])
            results.append(entry)

        return results

    def _simple_bm25_search(self, query: str, top_n: int) -> List[Dict[str, Any]]:
        """Simple BM25 without spaCy (fallback)."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            return []

        if self._bm25 is None:
            self._corpus = [
                entry.get("content", "").lower().split() for entry in self.text_data
            ]
            self._bm25 = BM25Okapi(self._corpus)

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)
        top_n_indices = np.argsort(scores)[::-1][:top_n]

        return [self.text_data[i] for i in top_n_indices]

    def embedding_search(self, query: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """
        Semantic similarity search using embeddings.

        Args:
            query: Search query
            top_n: Number of top results to return

        Returns:
            List of top matching entries
        """
        if self.embedding_model is None:
            logger.warning(
                "Embedding model not available. Falling back to fuzzy search."
            )
            return self.fuzzy_search(query, threshold=50)[:top_n]

        try:
            from sentence_transformers import util
        except ImportError:
            logger.error("sentence_transformers not installed")
            return []

        # Generate embeddings if not exists
        if self._text_embeddings is None:
            texts_content = [entry.get("content", "") for entry in self.text_data]
            self._text_embeddings = self.embedding_model.encode(
                texts_content, convert_to_tensor=True
            )

        # Encode query and compute similarities
        query_embedding = self.embedding_model.encode(query, convert_to_tensor=True)
        similarities = util.pytorch_cos_sim(query_embedding, self._text_embeddings)[0]

        # Get top results
        top_results = similarities.topk(k=min(top_n, len(self.text_data)))

        results = []
        for score, idx in zip(top_results.values, top_results.indices):
            entry = self.text_data[idx.item()].copy()
            entry["similarity_score"] = float(score)
            results.append(entry)

        return results

    def llm_summary(self, criteria: str) -> Dict[str, Any]:
        """
        Generate LLM-based summary of trajectory for given criteria.

        Args:
            criteria: The criteria to analyze for

        Returns:
            Dict with llm_response, trajectory_analysis, and other stats
        """
        if self.model is None:
            logger.warning("No model available for LLM summary")
            return {"llm_response": "Model not configured for LLM summary"}

        # Combine text data
        combined_text = "\n\n".join(
            [entry.get("content", "") for entry in self.text_data]
        )
        combined_text = truncate_string(combined_text, max_tokens=8000)

        logger.info(
            f"LLM summary: combined_text has {len(combined_text)} characters, {len(self.text_data)} entries"
        )

        # Generate prompt
        system_prompt = get_retrieve_system_prompt()
        user_prompt = get_retrieve_prompt(criteria, combined_text)

        logger.info(f"LLM summary: criteria='{criteria}'")
        logger.info(f"LLM summary: system_prompt length={len(system_prompt)}")
        logger.info(f"LLM summary: user_prompt length={len(user_prompt)}")

        try:
            from camel.messages import BaseMessage
            from camel.agents import ChatAgent

            # Create a ChatAgent with the model
            sys_msg = BaseMessage.make_assistant_message(
                role_name="Assistant", content=system_prompt
            )
            agent = ChatAgent(system_message=sys_msg, model=self.model)

            # Create user message
            user_msg = BaseMessage.make_user_message(
                role_name="User", content=user_prompt
            )

            # Get response from agent
            response = agent.step(user_msg)

            logger.info(f"LLM summary: response.msgs has {len(response.msgs)} messages")
            if response.msgs:
                logger.info(
                    f"LLM summary: first message content length={len(response.msgs[0].content)}"
                )

            llm_response = response.msgs[0].content if response.msgs else ""

            result = {
                "llm_response": llm_response,
                "trajectory_analysis": self.display_summary(
                    {"llm_response": llm_response}
                ),
            }
            return result

        except Exception as e:
            logger.error(f"LLM summary failed: {e}")
            return {"llm_response": f"Error generating summary: {e}"}

    def display(self, text_entries: List[Dict[str, Any]]) -> str:
        """
        Format text entries for display.

        Args:
            text_entries: List of text entries to display

        Returns:
            Formatted string output
        """
        output_str = ""
        for entry in text_entries:
            table = Table.grid(expand=True)
            table.add_column(justify="left")
            table.add_row(self._generate_metadata(entry))
            table.add_row(Text(entry.get("content", "")))

            panel = Panel(
                table,
                title="[bold magenta]Text Block[/bold magenta]",
                border_style="bold blue",
                title_align="left",
                padding=(1, 2),
            )

            with io.StringIO() as buf:
                temp_console = Console(file=buf, width=80, record=True)
                temp_console.print(panel)
                output_str += buf.getvalue()

        return output_str

    def display_summary(self, llm_stats: Dict[str, Any]) -> str:
        """
        Format LLM summary for display.

        Args:
            llm_stats: Dict containing llm_response

        Returns:
            Formatted string output
        """
        summary = llm_stats.get("llm_response", "")
        notice = "The following environment feedback is provided for reference only and does not serve as decisive evidence."

        panel = Panel(
            Text(notice + "\n\n" + summary),
            title="[bold magenta]Relevant Steps in Trajectory[/bold magenta]",
            border_style="bold blue",
            title_align="left",
            padding=(1, 2),
        )

        with io.StringIO() as buf:
            temp_console = Console(file=buf, width=80, record=True)
            temp_console.print(panel)
            return buf.getvalue()

    def _generate_metadata(self, text_entry: Dict[str, Any]) -> Text:
        """Generate metadata display for a text entry."""
        source = text_entry.get("source", "Unknown")
        title = text_entry.get("title", "Untitled")
        score_info = ""

        if "fuzzy_score" in text_entry:
            score_info = f" (Fuzzy: {text_entry['fuzzy_score']}%)"
        elif "bm25_score" in text_entry:
            score_info = f" (BM25: {text_entry['bm25_score']:.3f})"
        elif "similarity_score" in text_entry:
            score_info = f" (Similarity: {text_entry['similarity_score']:.3f})"

        return Text.from_markup(
            f"[bold cyan]Title:[/bold cyan] [bold white]{title}[/bold white]{score_info}\n"
            f"[bold cyan]Source:[/bold cyan] [bold white]{source}[/bold white]\n"
        )

    def get_tools(self):
        """
        Get CAMEL FunctionTools for this toolkit.

        Returns:
            List of FunctionTool objects
        """
        try:
            from camel.toolkits import FunctionTool
        except ImportError:
            logger.warning("CAMEL not installed, cannot create FunctionTools")
            return []

        tools = [
            FunctionTool(self.search),
            FunctionTool(self.accurate_search),
            FunctionTool(self.fuzzy_search),
            FunctionTool(self.bm25_search),
            FunctionTool(self.embedding_search),
        ]
        return tools

    def __repr__(self) -> str:
        """String representation."""
        return f"TextRetrieveToolkit(entries={len(self.text_data)}, file={self.trajectory_file})"
