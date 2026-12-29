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
File reading toolkit for CAMEL-based Agent-as-a-Judge.

Provides tools for reading various file formats including text, PDF, DOCX, JSON, etc.
"""

import json
import logging
from pathlib import Path
from typing import List

import pandas as pd
import charset_normalizer
import docx
import markdown
import PyPDF2
import yaml
from bs4 import BeautifulSoup
from pylatexenc.latex2text import LatexNodes2Text
from pptx import Presentation

from camel.toolkits import FunctionTool


logger = logging.getLogger(__name__)


class FileToolkit:
    """Toolkit for reading various file formats."""

    def __init__(self):
        self.reader_map = {
            ".txt": self._read_txt,
            ".pdf": self._read_pdf,
            ".docx": self._read_docx,
            ".json": self._read_json,
            ".jsonl": self._read_jsonl,
            ".xml": self._read_xml,
            ".yaml": self._read_yaml,
            ".yml": self._read_yaml,
            ".html": self._read_html,
            ".htm": self._read_html,
            ".md": self._read_markdown,
            ".markdown": self._read_markdown,
            ".tex": self._read_latex,
            ".pptx": self._read_pptx,
            ".xlsx": self._read_excel,
            ".csv": self._read_txt,
            ".py": self._read_code,
            ".js": self._read_code,
            ".ts": self._read_code,
            ".java": self._read_code,
            ".cpp": self._read_code,
            ".c": self._read_code,
            ".go": self._read_code,
            ".rs": self._read_code,
        }

    def read_file(self, file_path: str) -> str:
        """
        Read a file and return its content as a string.

        Args:
            file_path: Path to the file to read

        Returns:
            The content of the file as a string
        """
        path = Path(file_path)

        if not path.exists():
            return f"Error: File {file_path} does not exist."

        suffix = path.suffix.lower()
        reader = self.reader_map.get(suffix)

        if reader:
            try:
                return reader(path)
            except Exception as e:
                logger.error(f"Error reading {file_path}: {e}")
                return f"Error reading file: {e}"
        else:
            # Try to read as text
            try:
                return self._read_txt(path)
            except Exception:
                return f"Unsupported file format: {suffix}"

    def _read_txt(self, file_path: Path) -> str:
        """Read a text file."""
        try:
            content = charset_normalizer.from_path(file_path).best()
            return str(content) if content else ""
        except Exception:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()

    def _read_code(self, file_path: Path) -> str:
        """Read a code file."""
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    def _read_pdf(self, file_path: Path) -> str:
        """Read a PDF file."""
        reader = PyPDF2.PdfReader(file_path)
        text = ""
        for page_idx, page in enumerate(reader.pages):
            text += f"Page {page_idx + 1}:\n{page.extract_text()}\n"
        return text

    def _read_docx(self, file_path: Path) -> str:
        """Read a DOCX file."""
        doc = docx.Document(str(file_path))
        paragraphs = []
        for i, para in enumerate(doc.paragraphs):
            paragraphs.append(f"Paragraph {i + 1}:\n{para.text}")
        return "\n".join(paragraphs)

    def _read_json(self, file_path: Path) -> str:
        """Read a JSON file."""
        with open(file_path, "r") as f:
            data = json.load(f)
        return json.dumps(data, indent=2)

    def _read_jsonl(self, file_path: Path) -> str:
        """Read a JSON Lines file."""
        with open(file_path, "r") as f:
            lines = [json.loads(line) for line in f]
        return "\n".join([json.dumps(line, indent=2) for line in lines])

    def _read_xml(self, file_path: Path) -> str:
        """Read an XML file."""
        with open(file_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f, "xml")
        return soup.get_text()

    def _read_yaml(self, file_path: Path) -> str:
        """Read a YAML file."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return json.dumps(data, indent=2)

    def _read_html(self, file_path: Path) -> str:
        """Read an HTML file."""
        with open(file_path, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f, "html.parser")
        return soup.get_text()

    def _read_markdown(self, file_path: Path) -> str:
        """Read a Markdown file."""
        with open(file_path, "r", encoding="utf-8") as f:
            html = markdown.markdown(f.read())
            return BeautifulSoup(html, "html.parser").get_text()

    def _read_latex(self, file_path: Path) -> str:
        """Read a LaTeX file."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = f.read()
        return LatexNodes2Text().latex_to_text(data)

    def _read_pptx(self, file_path: Path) -> str:
        """Read a PowerPoint file."""
        presentation = Presentation(str(file_path))
        text = []
        for slide_idx, slide in enumerate(presentation.slides):
            text.append(f"Slide {slide_idx + 1}:")
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text.append(shape.text)
        return "\n".join(text)

    def _read_excel(self, file_path: Path) -> str:
        """Read an Excel file."""
        excel_data = pd.read_excel(file_path, sheet_name=None)
        sheets_text = []
        for sheet_name, data in excel_data.items():
            sheets_text.append(f"Sheet: {sheet_name}\n{data.to_string()}")
        return "\n\n".join(sheets_text)

    def get_tools(self) -> List[FunctionTool]:
        """Get the list of file reading tools."""
        return [
            FunctionTool(self.read_file),
        ]


def list_directory(directory_path: str, max_depth: int = 3) -> str:
    """
    List the contents of a directory recursively.

    Args:
        directory_path: Path to the directory
        max_depth: Maximum depth to traverse

    Returns:
        A formatted string showing the directory structure
    """
    path = Path(directory_path)
    if not path.exists():
        return f"Error: Directory {directory_path} does not exist."

    if not path.is_dir():
        return f"Error: {directory_path} is not a directory."

    def build_tree(current_path: Path, depth: int = 0) -> List[str]:
        if depth >= max_depth:
            return []

        lines = []
        indent = "  " * depth

        try:
            items = sorted(
                current_path.iterdir(), key=lambda x: (not x.is_dir(), x.name)
            )
            for item in items:
                if item.name.startswith("."):
                    continue
                if item.is_dir():
                    lines.append(f"{indent}{item.name}/")
                    lines.extend(build_tree(item, depth + 1))
                else:
                    lines.append(f"{indent}{item.name}")
        except PermissionError:
            lines.append(f"{indent}[Permission Denied]")

        return lines

    tree_lines = [f"{path.name}/"]
    tree_lines.extend(build_tree(path))
    return "\n".join(tree_lines)


def get_file_tools() -> List[FunctionTool]:
    """Get all file-related tools."""
    toolkit = FileToolkit()
    return [
        FunctionTool(toolkit.read_file),
        FunctionTool(list_directory),
    ]
