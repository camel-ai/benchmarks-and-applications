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
Main Judge Toolkit for CAMEL-based Agent-as-a-Judge.

Combines all toolkits: file reading, code search, trajectory analysis,
graph construction, multimodal reading, and statistics.

This is the comprehensive toolkit that matches the original agent_as_a_judge functionality.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from camel.toolkits import FunctionTool

from camel.camel_as_a_judge.toolkits.file_toolkit import FileToolkit, list_directory
from camel.camel_as_a_judge.toolkits.search_toolkit import (
    CodeSearchToolkit,
    TrajectorySearchToolkit,
)
from camel.camel_as_a_judge.toolkits.graph_toolkit import GraphToolkit
from camel.camel_as_a_judge.toolkits.text_retrieve_toolkit import TextRetrieveToolkit
from camel.camel_as_a_judge.toolkits.multimodal_toolkit import MultimodalToolkit


logger = logging.getLogger(__name__)


class JudgeToolkit:
    """
    Comprehensive toolkit for the Judge Agent.

    Provides all tools needed for evaluating code generation outputs:
    - File reading (multiple formats including images, videos, PDFs)
    - Directory listing and workspace structure
    - Code search (semantic, keyword, fuzzy)
    - Trajectory analysis (BM25, embedding, fuzzy, LLM summary)
    - Graph/AST construction
    - Multimodal content analysis
    - Workspace statistics

    This matches the full functionality of the original agent_as_a_judge.
    """

    def __init__(
        self,
        workspace_path: Optional[str] = None,
        trajectory_file: Optional[str] = None,
        include_dirs: Optional[List[str]] = None,
        exclude_dirs: Optional[List[str]] = None,
        exclude_files: Optional[List[str]] = None,
        model=None,
    ):
        self.workspace_path = Path(workspace_path) if workspace_path else None
        self.trajectory_file = Path(trajectory_file) if trajectory_file else None
        self.include_dirs = include_dirs or ["src", "results", "models", "data"]
        self.exclude_dirs = exclude_dirs or [
            "__pycache__",
            "env",
            ".git",
            "venv",
            "logs",
        ]
        self.exclude_files = exclude_files or [".DS_Store"]
        self.model = model

        # Initialize sub-toolkits
        self.file_toolkit = FileToolkit()
        self.code_search = CodeSearchToolkit(workspace_path)
        self.trajectory_search = TrajectorySearchToolkit(trajectory_file)

        # Lazy-loaded advanced toolkits
        self._graph_toolkit = None
        self._text_retrieve = None
        self._multimodal = None

        # Cache for workspace structure
        self._workspace_structure = None

        # Graph data cache
        self._graph = None
        self._tags = None

    @property
    def graph_toolkit(self) -> GraphToolkit:
        """Lazy-loaded graph toolkit for AST parsing."""
        if self._graph_toolkit is None and self.workspace_path:
            self._graph_toolkit = GraphToolkit(
                workspace_path=str(self.workspace_path),
                include_dirs=self.include_dirs,
                exclude_dirs=self.exclude_dirs,
                exclude_files=self.exclude_files,
            )
        return self._graph_toolkit

    @property
    def text_retrieve(self) -> TextRetrieveToolkit:
        """Lazy-loaded text retrieve toolkit for advanced trajectory search."""
        if self._text_retrieve is None and self.trajectory_file:
            self._text_retrieve = TextRetrieveToolkit(
                trajectory_file=str(self.trajectory_file), model=self.model
            )
        return self._text_retrieve

    @property
    def multimodal(self) -> MultimodalToolkit:
        """Lazy-loaded multimodal toolkit for image/video reading."""
        if self._multimodal is None:
            self._multimodal = MultimodalToolkit(model=self.model)
        return self._multimodal

    # ===== File Operations =====

    def read_file(
        self,
        file_path: str,
        line_start: Optional[int] = None,
        line_end: Optional[int] = None,
    ) -> str:
        """
        Read a file and return its content.

        Supports multiple formats: txt, pdf, docx, json, yaml, xml, html, md,
        tex, pptx, xlsx, csv, and code files (py, js, ts, java, etc.)

        Args:
            file_path: Path to the file to read
            line_start: Optional starting line number (1-indexed)
            line_end: Optional ending line number (1-indexed)

        Returns:
            The content of the file as a string
        """
        content = self.file_toolkit.read_file(file_path)

        # If line range is specified, extract those lines
        if line_start is not None or line_end is not None:
            lines = content.split("\n")
            start_idx = (line_start - 1) if line_start and line_start > 0 else 0
            end_idx = line_end if line_end else len(lines)
            content = "\n".join(lines[start_idx:end_idx])

        return content

    def read_image(
        self, file_path: str, task: Optional[str] = None
    ) -> Tuple[str, Dict]:
        """
        Read and analyze an image file.

        Args:
            file_path: Path to the image file
            task: Optional task/question about the image

        Returns:
            Tuple of (description, metadata)
        """
        if self.multimodal:
            return self.multimodal.read_image(file_path, task)
        return ("Multimodal toolkit not available", {})

    def read_video(
        self,
        file_path: str,
        task: Optional[str] = None,
        frame_interval: int = 30,
    ) -> Tuple[str, Dict]:
        """
        Read and analyze a video file.

        Args:
            file_path: Path to the video file
            task: Optional task/question about the video
            frame_interval: Interval between frames to analyze

        Returns:
            Tuple of (description, metadata)
        """
        if self.multimodal:
            return self.multimodal.read_video(file_path, task, frame_interval)
        return ("Multimodal toolkit not available", {})

    def list_workspace(self, max_depth: int = 3) -> str:
        """
        List the workspace directory structure.

        Args:
            max_depth: Maximum depth to traverse

        Returns:
            Formatted directory tree
        """
        if self.workspace_path is None:
            return "Error: Workspace path not configured."

        return list_directory(str(self.workspace_path), max_depth)

    def locate_files(self, pattern: str) -> str:
        """
        Locate files matching a pattern in the workspace.

        Args:
            pattern: Glob pattern or keyword to match files

        Returns:
            List of matching file paths
        """
        if self.workspace_path is None:
            return "Error: Workspace path not configured."

        matches = []
        for file_path in self.workspace_path.rglob("*"):
            if file_path.is_file():
                if pattern.lower() in file_path.name.lower():
                    matches.append(str(file_path))
                elif pattern.lower() in str(file_path).lower():
                    matches.append(str(file_path))

        if not matches:
            return f"No files matching '{pattern}' found."

        return "Found files:\n" + "\n".join(matches[:20])

    # ===== Code Search =====

    def search_code(
        self, query: str, search_type: str = "semantic", top_k: int = 5
    ) -> str:
        """
        Search for code in the workspace.

        Args:
            query: The search query
            search_type: Type of search - "semantic", "keyword", or "fuzzy"
            top_k: Number of results to return

        Returns:
            Search results with file paths and content previews
        """
        if not self.code_search.file_contents:
            if self.workspace_path:
                self.code_search.index_workspace(str(self.workspace_path))
            else:
                return "Error: Workspace not indexed. Please configure workspace_path."

        if search_type == "semantic":
            return self.code_search.semantic_search(query, top_k)
        elif search_type == "keyword":
            return self.code_search.keyword_search(query, top_k)
        elif search_type == "fuzzy":
            return self.code_search.fuzzy_search(query)
        else:
            return f"Unknown search type: {search_type}. Use 'semantic', 'keyword', or 'fuzzy'."

    # ===== Trajectory Search (Multi-Strategy) =====

    def search_trajectory(self, query: str, top_k: int = 5) -> str:
        """
        Search the execution trajectory for relevant steps.

        Args:
            query: The search query
            top_k: Number of results to return

        Returns:
            Relevant trajectory entries
        """
        if not self.trajectory_search.processed_data:
            if self.trajectory_file and self.trajectory_file.exists():
                self.trajectory_search.load_trajectory(str(self.trajectory_file))
            else:
                return "Error: No trajectory file loaded."

        return self.trajectory_search.search_trajectory(query, top_k)

    def trajectory_embedding_search(self, query: str, top_n: int = 5) -> List[Dict]:
        """
        Semantic search over trajectory using embeddings.

        Args:
            query: The search query
            top_n: Number of results

        Returns:
            List of relevant trajectory entries
        """
        if self.text_retrieve:
            return self.text_retrieve.embedding_search(query, top_n)
        return []

    def trajectory_bm25_search(self, query: str, top_n: int = 5) -> List[Dict]:
        """
        BM25-based search over trajectory.

        Args:
            query: The search query
            top_n: Number of results

        Returns:
            List of relevant trajectory entries
        """
        if self.text_retrieve:
            return self.text_retrieve.bm25_search(query, top_n)
        return []

    def trajectory_fuzzy_search(self, query: str, threshold: float = 0.7) -> List[Dict]:
        """
        Fuzzy search over trajectory.

        Args:
            query: The search query
            threshold: Similarity threshold (0-1)

        Returns:
            List of matching trajectory entries
        """
        if self.text_retrieve:
            return self.text_retrieve.fuzzy_search(query, threshold)
        return []

    def trajectory_accurate_search(self, query: str) -> List[Dict]:
        """
        Exact match search over trajectory.

        Args:
            query: The search query

        Returns:
            List of matching trajectory entries
        """
        if self.text_retrieve:
            return self.text_retrieve.accurate_search(query)
        return []

    def trajectory_llm_summary(self, criteria: str) -> Dict[str, Any]:
        """
        Get LLM-generated summary of trajectory relevant to criteria.

        This is the most powerful trajectory analysis method, using an LLM
        to analyze and summarize relevant trajectory steps.

        Args:
            criteria: The requirement/criteria to analyze

        Returns:
            Dict with trajectory_analysis, input_tokens, output_tokens, cost, inference_time
        """
        if self.text_retrieve:
            return self.text_retrieve.llm_summary(criteria)
        return {"trajectory_analysis": "Trajectory file not available.", "cost": 0}

    # ===== Graph/AST Operations =====

    def build_graph(self) -> Tuple[List, Any]:
        """
        Build the AST/code graph for the workspace.

        Returns:
            Tuple of (tags, graph)
        """
        if self.graph_toolkit is None:
            return ([], None)

        filepaths = self.graph_toolkit.list_all_files()
        # Handle both str and Path objects from list_all_files
        py_files = [
            str(f)
            for f in filepaths
            if (isinstance(f, Path) and f.suffix == ".py")
            or (isinstance(f, str) and f.endswith(".py"))
        ]

        if py_files:
            self._tags, self._graph = self.graph_toolkit.build(py_files)
            return (self._tags, self._graph)

        return ([], None)

    def get_tags(self, filepath: Optional[str] = None) -> List:
        """
        Get AST tags for file(s).

        Args:
            filepath: Optional specific file path

        Returns:
            List of Tag namedtuples
        """
        if self._tags is None:
            self.build_graph()

        if filepath and self._tags:
            return [t for t in self._tags if t.fname == filepath]

        return self._tags or []

    def get_code_structure(self) -> Dict:
        """
        Get the code structure (classes, functions, etc.).

        Returns:
            Dict with file paths and their code elements
        """
        if self.graph_toolkit:
            return self.graph_toolkit.create_structure()
        return {}

    def render_code_tree(self, filepath: str, lines: Optional[List[int]] = None) -> str:
        """
        Render a visual code tree for a file.

        Args:
            filepath: Path to the file
            lines: Optional specific line numbers

        Returns:
            Formatted code tree
        """
        if self.graph_toolkit:
            return self.graph_toolkit.render_tree(filepath, lines or [])
        return ""

    # ===== Workspace Info =====

    def get_workspace_info(self) -> str:
        """
        Get comprehensive workspace information.

        Returns:
            Workspace path, structure, and file statistics
        """
        if self.workspace_path is None:
            return "Error: Workspace path not configured."

        structure = list_directory(str(self.workspace_path), max_depth=2)

        # Count files by type
        file_counts = {}
        for file_path in self.workspace_path.rglob("*"):
            if file_path.is_file():
                ext = file_path.suffix.lower() or "no extension"
                file_counts[ext] = file_counts.get(ext, 0) + 1

        stats = "\nFile Statistics:\n"
        for ext, count in sorted(file_counts.items(), key=lambda x: -x[1])[:10]:
            stats += f"  {ext}: {count} files\n"

        return f"Workspace: {self.workspace_path}\n\nStructure:\n{structure}\n{stats}"

    def get_workspace_statistics(self) -> Dict[str, Any]:
        """
        Get detailed workspace statistics.

        Returns:
            Dict with total_files, code_files, non_code_files, lines_of_code
        """
        from camel.camel_as_a_judge.utils.statistics import Statistics

        if self.workspace_path:
            stats = Statistics(self.workspace_path)
            total_files, non_code, code, loc = stats.calculate_statistics()
            return {
                "total_files": total_files,
                "code_files": code,
                "non_code_files": non_code,
                "lines_of_code": loc,
                "file_breakdown": stats.get_file_type_breakdown(),
            }
        return {}

    # ===== Graph Persistence =====

    def save_graph(self, judge_workspace: Path):
        """
        Save graph and tags to disk.

        Args:
            judge_workspace: Directory to save to
        """
        if self._graph is not None:
            graph_file = judge_workspace / "graph.pkl"
            with open(graph_file, "wb") as f:
                pickle.dump(self._graph, f)

        if self._tags is not None:
            tags_file = judge_workspace / "tags.json"
            with open(tags_file, "w") as f:
                json.dump(
                    [
                        {
                            "fname": tag.fname,
                            "rel_fname": tag.rel_fname,
                            "line_number": tag.line,
                            "name": tag.name,
                            "identifier": tag.identifier,
                            "category": tag.category,
                            "details": tag.details,
                        }
                        for tag in self._tags
                    ],
                    f,
                    indent=4,
                )

    def load_graph(self, judge_workspace: Path) -> bool:
        """
        Load graph and tags from disk.

        Args:
            judge_workspace: Directory to load from

        Returns:
            True if loaded successfully
        """
        graph_file = judge_workspace / "graph.pkl"
        tags_file = judge_workspace / "tags.json"

        if graph_file.exists() and tags_file.exists():
            try:
                with open(graph_file, "rb") as f:
                    self._graph = pickle.load(f)
                with open(tags_file, "r") as f:
                    _tags_data = json.load(f)
                # Note: tags are loaded as dicts, not namedtuples
                return True
            except Exception as e:
                logger.warning(f"Failed to load graph: {e}")

        return False

    # ===== Setup =====

    def setup_workspace(
        self, workspace_path: str, trajectory_file: Optional[str] = None
    ):
        """
        Configure the workspace and trajectory file.

        Args:
            workspace_path: Path to the workspace directory
            trajectory_file: Optional path to the trajectory JSON file
        """
        self.workspace_path = Path(workspace_path)
        self.code_search = CodeSearchToolkit(workspace_path)

        if trajectory_file:
            self.trajectory_file = Path(trajectory_file)
            self.trajectory_search = TrajectorySearchToolkit(trajectory_file)
            self._text_retrieve = TextRetrieveToolkit(trajectory_file)

        # Index workspace
        self.code_search.index_workspace(workspace_path)

        # Load trajectory if available
        if trajectory_file and Path(trajectory_file).exists():
            self.trajectory_search.load_trajectory(trajectory_file)

    # ===== Tools Export =====

    def get_tools(self) -> List[FunctionTool]:
        """Get all judge tools as FunctionTool instances."""
        tools = [
            FunctionTool(self.read_file),
            FunctionTool(self.list_workspace),
            FunctionTool(self.locate_files),
            FunctionTool(self.search_code),
            FunctionTool(self.search_trajectory),
            FunctionTool(self.get_workspace_info),
        ]

        # Add multimodal tools if available
        if self.multimodal:
            tools.extend(
                [
                    FunctionTool(self.read_image),
                    FunctionTool(self.read_video),
                ]
            )

        return tools
