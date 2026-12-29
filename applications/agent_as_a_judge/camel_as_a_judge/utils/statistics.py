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
Statistics module for calculating workspace metrics.

Provides comprehensive statistics about codebases including:
- Line counts
- File counts by type
- Code complexity metrics
"""

import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)


# Common code file extensions
CODE_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".java",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".cs",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".scala",
    ".m",
    ".mm",
    ".r",
    ".jl",
    ".lua",
    ".pl",
    ".sh",
    ".bash",
    ".zsh",
}

# Documentation/text extensions
DOC_EXTENSIONS = {
    ".md",
    ".rst",
    ".txt",
    ".html",
    ".htm",
    ".xml",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
}

# Default directories to exclude
DEFAULT_EXCLUDE_DIRS = {
    "__pycache__",
    ".git",
    ".svn",
    ".hg",
    "node_modules",
    "venv",
    "env",
    ".venv",
    ".env",
    "dist",
    "build",
    ".tox",
    ".pytest_cache",
    ".mypy_cache",
    "eggs",
    ".eggs",
    "*.egg-info",
    ".cache",
}

# Default files to exclude
DEFAULT_EXCLUDE_FILES = {
    ".DS_Store",
    "Thumbs.db",
    ".gitignore",
    ".gitattributes",
}


class Statistics:
    """
    Calculate workspace metrics and statistics.

    Provides methods for analyzing codebases to gather metrics like
    line counts, file counts, and type breakdowns.
    """

    def __init__(
        self,
        workspace: Path,
        include_dirs: Optional[List[str]] = None,
        exclude_dirs: Optional[List[str]] = None,
        exclude_files: Optional[List[str]] = None,
    ):
        """
        Initialize statistics calculator.

        Args:
            workspace: Path to the workspace directory
            include_dirs: List of directories to include (all if None)
            exclude_dirs: List of directories to exclude
            exclude_files: List of files to exclude
        """
        self.workspace = Path(workspace)
        self.include_dirs = set(include_dirs) if include_dirs else None
        self.exclude_dirs = set(exclude_dirs) if exclude_dirs else DEFAULT_EXCLUDE_DIRS
        self.exclude_files = (
            set(exclude_files) if exclude_files else DEFAULT_EXCLUDE_FILES
        )

    def list_all_files(self, directory: Optional[Path] = None) -> List[Path]:
        """
        List all files in directory respecting include/exclude rules.

        Args:
            directory: Directory to scan (defaults to workspace)

        Returns:
            List of file paths
        """
        directory = directory or self.workspace
        files = []

        if not directory.exists():
            logger.warning(f"Directory {directory} does not exist")
            return files

        try:
            for item in directory.rglob("*"):
                if item.is_file():
                    # Check exclusions
                    if self._should_exclude(item):
                        continue
                    files.append(item)
        except PermissionError as e:
            logger.warning(f"Permission denied accessing {directory}: {e}")

        return files

    def list_code_files(self, directory: Optional[Path] = None) -> List[Path]:
        """
        List all code files in directory.

        Args:
            directory: Directory to scan (defaults to workspace)

        Returns:
            List of code file paths
        """
        all_files = self.list_all_files(directory)
        return [f for f in all_files if f.suffix.lower() in CODE_EXTENSIONS]

    def list_python_files(self, directory: Optional[Path] = None) -> List[Path]:
        """
        List all Python files in directory.

        Args:
            directory: Directory to scan (defaults to workspace)

        Returns:
            List of .py file paths
        """
        all_files = self.list_all_files(directory)
        return [f for f in all_files if f.suffix.lower() == ".py"]

    def _should_exclude(self, path: Path) -> bool:
        """
        Check if a path should be excluded.

        Args:
            path: Path to check

        Returns:
            True if should be excluded
        """
        # Check if in excluded directories
        for parent in path.parents:
            if parent.name in self.exclude_dirs:
                return True

        # Check if file is excluded
        if path.name in self.exclude_files:
            return True

        # Check include_dirs if specified
        if self.include_dirs:
            rel_path = path.relative_to(self.workspace)
            if rel_path.parts and rel_path.parts[0] not in self.include_dirs:
                # Allow files in root directory
                if len(rel_path.parts) > 1:
                    return True

        return False

    def count_lines_of_code(self, filepaths: List[Path]) -> Tuple[int, int]:
        """
        Count total lines of code in files.

        Args:
            filepaths: List of file paths to count

        Returns:
            Tuple of (total_lines, total_files_processed)
        """
        total_lines = 0
        total_files = 0

        for filepath in filepaths:
            try:
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()
                    total_lines += len(lines)
                    total_files += 1
            except Exception as e:
                logger.warning(f"Failed to process file {filepath}: {e}")

        return total_lines, total_files

    def count_non_empty_lines(self, filepaths: List[Path]) -> Tuple[int, int]:
        """
        Count non-empty lines of code (excludes blank lines).

        Args:
            filepaths: List of file paths to count

        Returns:
            Tuple of (non_empty_lines, total_files_processed)
        """
        total_lines = 0
        total_files = 0

        for filepath in filepaths:
            try:
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()
                    non_empty = sum(1 for line in lines if line.strip())
                    total_lines += non_empty
                    total_files += 1
            except Exception as e:
                logger.warning(f"Failed to process file {filepath}: {e}")

        return total_lines, total_files

    def get_file_type_breakdown(self) -> Dict[str, int]:
        """
        Get breakdown of files by extension.

        Returns:
            Dictionary mapping extensions to counts
        """
        all_files = self.list_all_files()
        breakdown = defaultdict(int)

        for file in all_files:
            ext = file.suffix.lower() or "(no extension)"
            breakdown[ext] += 1

        return dict(sorted(breakdown.items(), key=lambda x: -x[1]))

    def calculate_statistics(self) -> Tuple[int, int, int, int]:
        """
        Calculate comprehensive workspace statistics.

        Returns:
            Tuple of (total_files, non_code_files, code_files, lines_of_code)
        """
        if not self.workspace.exists():
            logger.warning(
                f"Workspace '{self.workspace.name}' does not exist. Skipping..."
            )
            return 0, 0, 0, 0

        logger.info(f"Processing workspace: {self.workspace.name}")

        # Get file counts
        all_files = self.list_all_files()
        code_files = self.list_code_files()
        python_files = self.list_python_files()

        total_files = len(all_files)
        code_file_count = len(code_files)
        non_code_files = total_files - code_file_count

        # Count lines in code files
        lines_of_code, _ = self.count_lines_of_code(code_files)

        logger.info(f"  Total files: {total_files}")
        logger.info(f"  Non-code files: {non_code_files}")
        logger.info(f"  Code files: {code_file_count}")
        logger.info(f"  Python files: {len(python_files)}")
        logger.info(f"  Lines of code: {lines_of_code}")

        return total_files, non_code_files, code_file_count, lines_of_code

    def get_summary(self) -> Dict[str, Any]:
        """
        Get a comprehensive summary of workspace statistics.

        Returns:
            Dictionary with all statistics
        """
        total_files, non_code_files, code_files, loc = self.calculate_statistics()
        type_breakdown = self.get_file_type_breakdown()

        python_files = self.list_python_files()
        python_loc, _ = self.count_lines_of_code(python_files)
        python_non_empty_loc, _ = self.count_non_empty_lines(python_files)

        return {
            "workspace": str(self.workspace),
            "total_files": total_files,
            "code_files": code_files,
            "non_code_files": non_code_files,
            "lines_of_code": loc,
            "python_files": len(python_files),
            "python_lines_of_code": python_loc,
            "python_non_empty_lines": python_non_empty_loc,
            "file_type_breakdown": type_breakdown,
        }

    def __repr__(self) -> str:
        """String representation."""
        return f"Statistics(workspace={self.workspace})"
