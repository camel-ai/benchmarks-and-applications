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
Graph Toolkit for CAMEL-based Agent-as-a-Judge.

Constructs code graphs from workspaces using AST parsing and Tree-sitter.
Provides code structure analysis, tag extraction, and graph-based relationships.
"""

import os
import ast
import json
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)

# Tag namedtuple for storing code element information
Tag = namedtuple(
    "Tag",
    [
        "rel_fname",  # Relative file path
        "fname",  # Absolute file path
        "line",  # Line numbers [start, end]
        "name",  # Element name
        "identifier",  # "def" (definition) or "ref" (reference)
        "category",  # "class" or "function"
        "details",  # Code content or method names for classes
    ],
)


class GraphToolkit:
    """
    AST parsing and code graph construction toolkit.

    Provides:
    - Directory structure parsing
    - Python AST analysis
    - Tree-sitter based tag extraction (when available)
    - NetworkX graph construction
    - Code rendering with context
    """

    def __init__(
        self,
        workspace_path: str,
        include_dirs: Optional[List[str]] = None,
        exclude_dirs: Optional[List[str]] = None,
        exclude_files: Optional[List[str]] = None,
    ):
        """
        Initialize the graph toolkit.

        Args:
            workspace_path: Root path of the workspace
            include_dirs: Directories to include (all if None)
            exclude_dirs: Directories to exclude
            exclude_files: Files to exclude
        """
        self.root = Path(workspace_path)
        self.include_dirs = include_dirs
        self.exclude_dirs = set(
            exclude_dirs
            or [
                "__pycache__",
                "env",
                "venv",
                ".git",
                "node_modules",
                "dist",
                "build",
                ".tox",
                ".pytest_cache",
                ".mypy_cache",
            ]
        )
        self.exclude_files = set(exclude_files or [".DS_Store", "*.pyc"])

        # Cached data
        self.structure: Dict[str, Any] = {}
        self.tags: List[Tag] = []
        self.graph = None  # NetworkX MultiDiGraph
        self.tree_cache: Dict[Tuple, str] = {}
        self.warned_files: Set[str] = set()

        # Lazy-loaded components
        self._tree_sitter_available = None
        self._networkx_available = None

    @property
    def tree_sitter_available(self) -> bool:
        """Check if tree-sitter is available."""
        if self._tree_sitter_available is None:
            try:
                from tree_sitter_languages import get_language, get_parser  # noqa: F401
                from grep_ast import TreeContext, filename_to_lang  # noqa: F401

                self._tree_sitter_available = True
            except ImportError:
                self._tree_sitter_available = False
                logger.info("tree_sitter_languages not available, using AST only")
        return self._tree_sitter_available

    @property
    def networkx_available(self) -> bool:
        """Check if networkx is available."""
        if self._networkx_available is None:
            try:
                import networkx as nx  # noqa: F401

                self._networkx_available = True
            except ImportError:
                self._networkx_available = False
                logger.warning("networkx not available, graph features disabled")
        return self._networkx_available

    def build(
        self,
        filepaths: Optional[List[str]] = None,
    ) -> Tuple[List[Tag], Any]:
        """
        Build code graph from files.

        Args:
            filepaths: List of file paths to process (uses all Python files if None)

        Returns:
            Tuple of (tags list, NetworkX graph or None)
        """
        if filepaths is None:
            filepaths = self.list_python_files()

        if not filepaths:
            return [], None

        # Build structure first
        if not self.structure:
            self.structure = self.create_structure()

        # Get tags from files
        self.tags = self._get_tags_from_files(filepaths)

        # Build graph if networkx available
        if self.networkx_available:
            self.graph = self._tags_to_graph(self.tags)
        else:
            self.graph = None

        return self.tags, self.graph

    def _get_tags_from_files(self, filepaths: List[str]) -> List[Tag]:
        """Extract tags from files using parallel processing."""
        tags = []
        filepaths = sorted(set(filepaths))

        try:
            with ThreadPoolExecutor(max_workers=4) as executor:
                future_to_filepath = {
                    executor.submit(self._process_file, fp): fp for fp in filepaths
                }

                for future in as_completed(future_to_filepath):
                    try:
                        file_tags = future.result()
                        if file_tags:
                            tags.extend(file_tags)
                    except Exception as e:
                        filepath = future_to_filepath[future]
                        logger.warning(f"Error processing {filepath}: {e}")

        except RecursionError:
            logger.error("Recursion error - workspace may be too large")
            return []

        return tags

    def _process_file(self, filepath: str) -> List[Tag]:
        """Process a single file to extract tags."""
        filepath = Path(filepath)

        if not filepath.is_file():
            return []

        if not str(filepath).endswith(".py"):
            return []

        try:
            rel_path = filepath.relative_to(self.root)
        except ValueError:
            rel_path = filepath

        # Use tree-sitter if available, otherwise use AST
        if self.tree_sitter_available:
            return self._get_tags_tree_sitter(str(filepath), str(rel_path))
        else:
            return self._get_tags_ast(str(filepath), str(rel_path))

    def _get_tags_ast(self, filepath: str, rel_filepath: str) -> List[Tag]:
        """Extract tags using Python AST."""
        tags = []

        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            tree = ast.parse(content)
            lines = content.splitlines()

            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    # Extract class methods
                    methods = [
                        n.name for n in node.body if isinstance(n, ast.FunctionDef)
                    ]

                    tags.append(
                        Tag(
                            rel_fname=rel_filepath,
                            fname=filepath,
                            line=[node.lineno, node.end_lineno or node.lineno],
                            name=node.name,
                            identifier="def",
                            category="class",
                            details="\n".join(methods),
                        )
                    )

                elif isinstance(node, ast.FunctionDef):
                    # Skip methods (already handled in class)
                    if any(
                        isinstance(parent, ast.ClassDef)
                        for parent in ast.walk(tree)
                        if hasattr(parent, "body")
                        and node in getattr(parent, "body", [])
                    ):
                        continue

                    # Get function code
                    start_line = node.lineno - 1
                    end_line = node.end_lineno or node.lineno
                    func_code = "\n".join(lines[start_line:end_line])

                    tags.append(
                        Tag(
                            rel_fname=rel_filepath,
                            fname=filepath,
                            line=[node.lineno, end_line],
                            name=node.name,
                            identifier="def",
                            category="function",
                            details=func_code,
                        )
                    )

        except SyntaxError as e:
            logger.warning(f"Syntax error in {filepath}: {e}")
        except Exception as e:
            logger.warning(f"Error parsing {filepath}: {e}")

        return tags

    def _get_tags_tree_sitter(self, filepath: str, rel_filepath: str) -> List[Tag]:
        """Extract tags using tree-sitter (more comprehensive)."""
        try:
            from tree_sitter_languages import get_language, get_parser
            from grep_ast import filename_to_lang
        except ImportError:
            return self._get_tags_ast(filepath, rel_filepath)

        tags = []

        try:
            lang = filename_to_lang(filepath)
            if not lang:
                return self._get_tags_ast(filepath, rel_filepath)

            language = get_language(lang)
            parser = get_parser(lang)

            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                code = f.read()

            # Preprocess code
            code = self._preprocess_code(code)
            tree = parser.parse(bytes(code, "utf-8"))
            codelines = code.splitlines()

            # Query for definitions
            query_scm = """
            (class_definition
              name: (identifier) @name.definition.class) @definition.class

            (function_definition
              name: (identifier) @name.definition.function) @definition.function

            (call
              function: [
                (identifier) @name.reference.call
                (attribute
                  attribute: (identifier) @name.reference.call)
              ]) @reference.call
            """

            query = language.query(query_scm)
            captures = query.captures(tree.root_node)

            for node, tag_type in captures:
                if tag_type.startswith("name.definition."):
                    identifier = "def"
                elif tag_type.startswith("name.reference."):
                    identifier = "ref"
                else:
                    continue

                line = node.start_point[0]
                cur_line = codelines[line] if line < len(codelines) else ""
                category = "class" if "class " in cur_line else "function"
                name = node.text.decode("utf-8")

                # Skip built-ins
                if (
                    name in dir(__builtins__)
                    if isinstance(__builtins__, dict)
                    else dir(__builtins__)
                ):
                    continue

                tags.append(
                    Tag(
                        rel_fname=rel_filepath,
                        fname=filepath,
                        line=[node.start_point[0], node.end_point[0]],
                        name=name,
                        identifier=identifier,
                        category=category,
                        details=cur_line,
                    )
                )

        except Exception as e:
            logger.warning(
                f"Tree-sitter error for {filepath}, falling back to AST: {e}"
            )
            return self._get_tags_ast(filepath, rel_filepath)

        return tags

    def _preprocess_code(self, code: str) -> str:
        """Preprocess code for parsing."""
        code = code.replace("\ufeff", "")  # Remove BOM
        return code

    def _tags_to_graph(self, tags: List[Tag]):
        """Convert tags to NetworkX graph."""
        if not self.networkx_available:
            return None

        import networkx as nx

        G = nx.MultiDiGraph()

        # Add nodes
        for tag in tags:
            G.add_node(
                tag.name,
                category=tag.category,
                details=tag.details,
                fname=tag.fname,
                line=tag.line,
                identifier=tag.identifier,
            )

        # Add edges for class methods
        for tag in tags:
            if tag.category == "class" and tag.identifier == "def":
                methods = tag.details.split("\n")
                for method in methods:
                    method = method.strip()
                    if method and G.has_node(method):
                        G.add_edge(tag.name, method)

        # Add reference edges
        refs = [t for t in tags if t.identifier == "ref"]
        defs = [t for t in tags if t.identifier == "def"]

        for ref in refs:
            for def_tag in defs:
                if ref.name == def_tag.name:
                    G.add_edge(ref.name, def_tag.name)

        return G

    def create_structure(self, directory: Optional[Path] = None) -> Dict[str, Any]:
        """
        Create directory structure with parsed Python info.

        Args:
            directory: Directory to parse (defaults to workspace root)

        Returns:
            Nested dictionary representing the structure
        """
        directory = directory or self.root
        structure = {}

        for root, dirs, files in os.walk(directory):
            # Filter directories
            dirs[:] = [
                d for d in dirs if d not in self.exclude_dirs and not d.startswith(".")
            ]

            rel_root = os.path.relpath(root, directory)
            current = structure

            if rel_root != ".":
                for part in rel_root.split(os.sep):
                    if part not in current:
                        current[part] = {}
                    current = current[part]

            for filename in files:
                if filename in self.exclude_files or filename.startswith("."):
                    continue

                filepath = os.path.join(root, filename)

                if filename.endswith(".py"):
                    try:
                        class_info, func_info, code_lines = self._parse_python_file(
                            filepath
                        )
                        current[filename] = {
                            "classes": class_info,
                            "functions": func_info,
                            "code": code_lines,
                        }
                    except Exception as e:
                        logger.warning(f"Error parsing {filepath}: {e}")
                        current[filename] = {}
                else:
                    current[filename] = {}

        self.structure = structure
        return structure

    def _parse_python_file(self, filepath: str) -> Tuple[List, List, List]:
        """
        Parse Python file for classes and functions.

        Returns:
            Tuple of (class_info, function_info, code_lines)
        """
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        try:
            tree = ast.parse(content)
        except SyntaxError:
            return [], [], []

        lines = content.splitlines()
        class_info = []
        function_info = []
        class_methods = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                methods = []
                for n in node.body:
                    if isinstance(n, ast.FunctionDef):
                        methods.append(
                            {
                                "name": n.name,
                                "start_line": n.lineno,
                                "end_line": n.end_lineno,
                                "text": lines[n.lineno - 1 : n.end_lineno]
                                if n.end_lineno
                                else [],
                            }
                        )
                        class_methods.add(n.name)

                class_info.append(
                    {
                        "name": node.name,
                        "start_line": node.lineno,
                        "end_line": node.end_lineno,
                        "text": lines[node.lineno - 1 : node.end_lineno]
                        if node.end_lineno
                        else [],
                        "methods": methods,
                    }
                )

            elif isinstance(node, ast.FunctionDef) and node.name not in class_methods:
                function_info.append(
                    {
                        "name": node.name,
                        "start_line": node.lineno,
                        "end_line": node.end_lineno,
                        "text": lines[node.lineno - 1 : node.end_lineno]
                        if node.end_lineno
                        else [],
                    }
                )

        return class_info, function_info, lines

    def list_all_files(self, directory: Optional[Path] = None) -> List[str]:
        """List all files respecting include/exclude rules."""
        directory = directory or self.root
        files = []
        include_all = self.include_dirs is None

        for root, dirs, filenames in os.walk(directory):
            # Filter directories
            dirs[:] = [
                d for d in dirs if d not in self.exclude_dirs and not d.startswith(".")
            ]

            if include_all or any(inc in root for inc in (self.include_dirs or [])):
                for filename in filenames:
                    if filename.startswith("."):
                        continue
                    if any(exc in filename for exc in self.exclude_files):
                        continue
                    files.append(os.path.join(root, filename))

        return files

    def list_python_files(self, directory: Optional[Path] = None) -> List[str]:
        """List all Python files."""
        all_files = self.list_all_files(directory)
        return [f for f in all_files if f.endswith(".py")]

    def save_graph(self, save_path: str) -> bool:
        """Save graph to pickle file."""
        if self.graph is None:
            logger.warning("No graph to save")
            return False

        try:
            with open(save_path, "wb") as f:
                pickle.dump(self.graph, f)
            logger.info(f"Saved graph to {save_path}")
            return True
        except Exception as e:
            logger.error(f"Error saving graph: {e}")
            return False

    def load_graph(self, load_path: str) -> bool:
        """Load graph from pickle file."""
        try:
            with open(load_path, "rb") as f:
                self.graph = pickle.load(f)
            logger.info(f"Loaded graph from {load_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading graph: {e}")
            return False

    def save_tags(self, save_path: str) -> bool:
        """Save tags to JSON file."""
        try:
            tags_data = [
                {
                    "file_path": tag.fname,
                    "relative_file_path": tag.rel_fname,
                    "line_number": tag.line,
                    "name": tag.name,
                    "identifier": tag.identifier,
                    "category": tag.category,
                    "details": tag.details,
                }
                for tag in self.tags
            ]

            with open(save_path, "w") as f:
                json.dump(tags_data, f, indent=2)

            logger.info(f"Saved {len(tags_data)} tags to {save_path}")
            return True
        except Exception as e:
            logger.error(f"Error saving tags: {e}")
            return False

    def save_structure(self, save_path: str) -> bool:
        """Save directory structure to JSON file."""
        try:
            data = {
                "workspace": str(self.root),
                "tree_structure": self.structure,
            }

            with open(save_path, "w") as f:
                json.dump(data, f, indent=2)

            logger.info(f"Saved structure to {save_path}")
            return True
        except Exception as e:
            logger.error(f"Error saving structure: {e}")
            return False

    def render_tree(
        self,
        filepath: str,
        lines_of_interest: List[int],
    ) -> str:
        """
        Render code with context around lines of interest.

        Args:
            filepath: Path to the file
            lines_of_interest: Line numbers to highlight

        Returns:
            Formatted code string
        """
        try:
            rel_path = Path(filepath).relative_to(self.root)
        except ValueError:
            rel_path = Path(filepath)

        cache_key = (str(rel_path), tuple(sorted(lines_of_interest)))
        if cache_key in self.tree_cache:
            return self.tree_cache[cache_key]

        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                code = f.read()
        except Exception:
            return ""

        if not code.endswith("\n"):
            code += "\n"

        # Try to use grep_ast for better rendering
        if self.tree_sitter_available:
            try:
                from grep_ast import TreeContext

                context = TreeContext(
                    str(rel_path),
                    code,
                    color=False,
                    line_number=True,
                    child_context=False,
                    last_line=False,
                    margin=0,
                    mark_lois=True,
                    loi_pad=2,
                    show_top_of_file_parent_scope=False,
                )

                context.add_lines_of_interest(lines_of_interest)
                context.add_context()
                result = context.format()
                self.tree_cache[cache_key] = result
                return result

            except Exception as e:
                logger.debug(f"grep_ast rendering failed: {e}")

        # Fallback: simple line extraction
        lines = code.splitlines()
        result_lines = []

        for loi in sorted(set(lines_of_interest)):
            start = max(0, loi - 3)
            end = min(len(lines), loi + 3)

            for i in range(start, end):
                marker = ">>> " if i == loi else "    "
                result_lines.append(f"{marker}{i+1:4d}: {lines[i]}")

            result_lines.append("")

        result = "\n".join(result_lines)
        self.tree_cache[cache_key] = result
        return result

    def get_function_by_name(self, name: str) -> Optional[Tag]:
        """Find a function tag by name."""
        for tag in self.tags:
            if (
                tag.name == name
                and tag.category == "function"
                and tag.identifier == "def"
            ):
                return tag
        return None

    def get_class_by_name(self, name: str) -> Optional[Tag]:
        """Find a class tag by name."""
        for tag in self.tags:
            if tag.name == name and tag.category == "class" and tag.identifier == "def":
                return tag
        return None

    def get_tools(self):
        """Get CAMEL FunctionTools for this toolkit."""
        try:
            from camel.toolkits import FunctionTool
        except ImportError:
            logger.warning("CAMEL not installed, cannot create FunctionTools")
            return []

        return [
            FunctionTool(self.list_all_files),
            FunctionTool(self.list_python_files),
            FunctionTool(self.render_tree),
        ]

    def __repr__(self) -> str:
        """String representation."""
        return f"GraphToolkit(root={self.root}, tags={len(self.tags)})"
