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
Research Paper Toolkit for CAMEL-based Agent-as-a-Judge.

Provides specialized tools for reading, analyzing, and benchmarking
research papers including text, figures, tables, and equations.
"""

import re
import json
import logging
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class PaperSection:
    """Represents a section of a research paper."""

    title: str
    content: str
    start_page: int
    end_page: int


@dataclass
class PaperFigure:
    """Represents a figure extracted from a paper."""

    figure_id: str
    caption: str
    page: int
    image_path: Optional[str] = None
    analysis: Optional[str] = None


@dataclass
class PaperTable:
    """Represents a table extracted from a paper."""

    table_id: str
    caption: str
    content: str
    page: int


@dataclass
class ParsedPaper:
    """Complete parsed research paper."""

    file_path: str
    title: str
    abstract: str
    sections: List[PaperSection]
    figures: List[PaperFigure]
    tables: List[PaperTable]
    references: List[str]
    full_text: str
    page_count: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "file_path": self.file_path,
            "title": self.title,
            "abstract": self.abstract,
            "sections": [asdict(s) for s in self.sections],
            "figures": [asdict(f) for f in self.figures],
            "tables": [asdict(t) for t in self.tables],
            "references": self.references,
            "full_text": self.full_text[:5000] + "..."
            if len(self.full_text) > 5000
            else self.full_text,
            "page_count": self.page_count,
        }


class ResearchPaperToolkit:
    """
    Toolkit for reading and analyzing research papers.

    Features:
    - PDF text extraction with section parsing
    - Figure and table extraction
    - Image analysis using multimodal LLM
    - Multi-strategy search over paper content
    - Benchmark creation from papers
    """

    def __init__(self, model=None, output_dir: Optional[str] = None):
        """
        Initialize the research paper toolkit.

        Args:
            model: Optional CAMEL model for multimodal analysis
            output_dir: Directory for extracted content
        """
        self.model = model
        self.output_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp())
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._papers: Dict[str, ParsedPaper] = {}
        self._fitz_available = None
        self._pdf2image_available = None

    @property
    def fitz_available(self) -> bool:
        """Check if PyMuPDF (fitz) is available."""
        if self._fitz_available is None:
            try:
                import fitz  # noqa: F401

                self._fitz_available = True
            except ImportError:
                self._fitz_available = False
                logger.info("PyMuPDF not available. Install with: pip install pymupdf")
        return self._fitz_available

    @property
    def pdf2image_available(self) -> bool:
        """Check if pdf2image is available."""
        if self._pdf2image_available is None:
            try:
                from pdf2image import convert_from_path  # noqa: F401

                self._pdf2image_available = True
            except ImportError:
                self._pdf2image_available = False
                logger.info(
                    "pdf2image not available. Install with: pip install pdf2image"
                )
        return self._pdf2image_available

    def read_paper(self, file_path: str) -> ParsedPaper:
        """
        Read and parse a research paper.

        Args:
            file_path: Path to the PDF file

        Returns:
            ParsedPaper object with all extracted content
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Paper not found: {file_path}")

        if file_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected PDF file, got: {file_path.suffix}")

        # Check cache
        cache_key = str(file_path)
        if cache_key in self._papers:
            return self._papers[cache_key]

        # Extract content
        if self.fitz_available:
            paper = self._read_with_fitz(file_path)
        else:
            paper = self._read_with_pypdf2(file_path)

        self._papers[cache_key] = paper
        return paper

    def _read_with_fitz(self, file_path: Path) -> ParsedPaper:
        """Read paper using PyMuPDF (better quality)."""
        import fitz

        doc = fitz.open(file_path)

        # Extract full text
        full_text = ""
        page_texts = []
        for page_num, page in enumerate(doc):
            text = page.get_text()
            full_text += f"\n--- Page {page_num + 1} ---\n{text}"
            page_texts.append(text)

        # Extract title (usually first large text)
        title = self._extract_title(page_texts[0] if page_texts else "")

        # Extract abstract
        abstract = self._extract_abstract(full_text)

        # Extract sections
        sections = self._extract_sections(full_text)

        # Extract figures with images
        figures = self._extract_figures_fitz(doc, file_path)

        # Extract tables
        tables = self._extract_tables(full_text)

        # Extract references
        references = self._extract_references(full_text)

        doc.close()

        return ParsedPaper(
            file_path=str(file_path),
            title=title,
            abstract=abstract,
            sections=sections,
            figures=figures,
            tables=tables,
            references=references,
            full_text=full_text,
            page_count=len(page_texts),
        )

    def _read_with_pypdf2(self, file_path: Path) -> ParsedPaper:
        """Read paper using PyPDF2 (fallback)."""
        import PyPDF2

        reader = PyPDF2.PdfReader(file_path)

        full_text = ""
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            full_text += f"\n--- Page {page_num + 1} ---\n{text}"

        title = self._extract_title(full_text[:2000])
        abstract = self._extract_abstract(full_text)
        sections = self._extract_sections(full_text)
        tables = self._extract_tables(full_text)
        references = self._extract_references(full_text)

        # Cannot extract images with PyPDF2
        figures = self._extract_figure_captions(full_text)

        return ParsedPaper(
            file_path=str(file_path),
            title=title,
            abstract=abstract,
            sections=sections,
            figures=figures,
            tables=tables,
            references=references,
            full_text=full_text,
            page_count=len(reader.pages),
        )

    def _extract_title(self, text: str) -> str:
        """Extract paper title from first page."""
        lines = text.strip().split("\n")
        # Title is usually in first few non-empty lines
        for line in lines[:10]:
            line = line.strip()
            if len(line) > 20 and not line.lower().startswith(
                ("abstract", "arxiv", "http")
            ):
                return line
        return "Unknown Title"

    def _extract_abstract(self, text: str) -> str:
        """Extract abstract from paper."""
        # Common patterns for abstract
        patterns = [
            r"Abstract[:\s]*\n(.*?)(?=\n\s*(?:1\.|Introduction|Keywords|1\s+Introduction))",
            r"ABSTRACT[:\s]*\n(.*?)(?=\n\s*(?:1\.|Introduction|Keywords|1\s+Introduction))",
            r"Abstract[:\s]*(.*?)(?=\n\s*\n)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                abstract = match.group(1).strip()
                # Clean up
                abstract = re.sub(r"\s+", " ", abstract)
                return abstract[:2000]  # Limit length

        return ""

    def _extract_sections(self, text: str) -> List[PaperSection]:
        """Extract paper sections."""
        sections = []

        # Common section patterns
        section_pattern = r"\n\s*(\d+\.?\s+[A-Z][^\n]+)\n"
        matches = list(re.finditer(section_pattern, text))

        for i, match in enumerate(matches):
            title = match.group(1).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

            content = text[start:end].strip()

            # Estimate page from position
            page = text[:start].count("--- Page")

            sections.append(
                PaperSection(
                    title=title,
                    content=content[:3000],  # Limit content length
                    start_page=page,
                    end_page=page,
                )
            )

        return sections

    def _extract_figures_fitz(self, doc, file_path: Path) -> List[PaperFigure]:
        """Extract figures using PyMuPDF."""

        figures = []
        figure_dir = self.output_dir / file_path.stem / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)

        for page_num, page in enumerate(doc):
            # Get images from page
            images = page.get_images(full=True)

            for img_idx, img in enumerate(images):
                xref = img[0]

                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]

                    # Save image
                    image_path = (
                        figure_dir / f"page{page_num + 1}_img{img_idx + 1}.{image_ext}"
                    )
                    with open(image_path, "wb") as f:
                        f.write(image_bytes)

                    # Try to find caption
                    caption = self._find_figure_caption(page.get_text(), img_idx)

                    figures.append(
                        PaperFigure(
                            figure_id=f"fig_{page_num + 1}_{img_idx + 1}",
                            caption=caption,
                            page=page_num + 1,
                            image_path=str(image_path),
                        )
                    )

                except Exception as e:
                    logger.warning(
                        f"Could not extract image {img_idx} from page {page_num}: {e}"
                    )

        return figures

    def _extract_figure_captions(self, text: str) -> List[PaperFigure]:
        """Extract figure captions when images cannot be extracted."""
        figures = []

        # Pattern for figure captions
        pattern = r"(Figure|Fig\.?)\s*(\d+)[:\.]?\s*([^\n]+(?:\n[^\n]+)?)"

        for match in re.finditer(pattern, text, re.IGNORECASE):
            fig_num = match.group(2)
            caption = match.group(3).strip()

            # Estimate page
            page = text[: match.start()].count("--- Page")

            figures.append(
                PaperFigure(
                    figure_id=f"fig_{fig_num}",
                    caption=caption,
                    page=page,
                )
            )

        return figures

    def _find_figure_caption(self, page_text: str, img_idx: int) -> str:
        """Find caption for a figure on a page."""
        pattern = r"(Figure|Fig\.?)\s*\d+[:\.]?\s*([^\n]+)"
        matches = list(re.finditer(pattern, page_text, re.IGNORECASE))

        if img_idx < len(matches):
            return matches[img_idx].group(0)
        return "No caption found"

    def _extract_tables(self, text: str) -> List[PaperTable]:
        """Extract table captions and content."""
        tables = []

        # Pattern for table captions
        pattern = r"(Table)\s*(\d+)[:\.]?\s*([^\n]+)"

        for match in re.finditer(pattern, text, re.IGNORECASE):
            table_num = match.group(2)
            caption = match.group(3).strip()
            page = text[: match.start()].count("--- Page")

            # Try to extract table content (simplified)
            end_pos = match.end()
            content_end = text.find("\n\n", end_pos)
            if content_end == -1:
                content_end = end_pos + 500
            content = text[end_pos:content_end].strip()

            tables.append(
                PaperTable(
                    table_id=f"table_{table_num}",
                    caption=caption,
                    content=content[:1000],
                    page=page,
                )
            )

        return tables

    def _extract_references(self, text: str) -> List[str]:
        """Extract references from paper."""
        references = []

        # Find references section
        ref_start = re.search(r"\n\s*(References|REFERENCES|Bibliography)\s*\n", text)
        if ref_start:
            ref_text = text[ref_start.end() :]

            # Extract individual references
            ref_pattern = r"\[\d+\]\s*([^\[]+)"
            for match in re.finditer(ref_pattern, ref_text):
                ref = match.group(1).strip()
                if len(ref) > 20:
                    references.append(ref[:300])

        return references[:50]  # Limit to 50 references

    def analyze_figure(
        self,
        figure: PaperFigure,
        task: Optional[str] = None,
    ) -> str:
        """
        Analyze a figure using multimodal LLM.

        Args:
            figure: PaperFigure object with image_path
            task: Analysis task/prompt

        Returns:
            Analysis description
        """
        if not figure.image_path or not Path(figure.image_path).exists():
            return "No image available for analysis"

        if self.model is None:
            return "Model not configured for multimodal analysis"

        if task is None:
            task = f"""Analyze this figure from a research paper.
            Caption: {figure.caption}

            Describe:
            1. What type of visualization is this (chart, diagram, photo, etc.)?
            2. What are the key elements and their relationships?
            3. What data or concepts does it represent?
            4. What are the main findings or takeaways?
            """

        try:
            from camel_as_a_judge.toolkits.multimodal_toolkit import MultimodalToolkit

            multimodal = MultimodalToolkit(model=self.model)
            description, stats = multimodal.read_image(figure.image_path, task)

            figure.analysis = description
            return description

        except Exception as e:
            logger.error(f"Error analyzing figure: {e}")
            return f"Error: {e}"

    def search_paper(
        self,
        paper: ParsedPaper,
        query: str,
        search_type: str = "semantic",
    ) -> List[Dict[str, Any]]:
        """
        Search within a paper.

        Args:
            paper: ParsedPaper object
            query: Search query
            search_type: "semantic", "keyword", "fuzzy"

        Returns:
            List of matching sections/content
        """
        results = []

        # Search in sections
        for section in paper.sections:
            if search_type == "keyword":
                if query.lower() in section.content.lower():
                    results.append(
                        {
                            "type": "section",
                            "title": section.title,
                            "content": section.content[:500],
                            "page": section.start_page,
                        }
                    )
            elif search_type == "fuzzy":
                try:
                    from rapidfuzz import fuzz

                    score = fuzz.partial_ratio(query.lower(), section.content.lower())
                    if score > 70:
                        results.append(
                            {
                                "type": "section",
                                "title": section.title,
                                "content": section.content[:500],
                                "page": section.start_page,
                                "score": score,
                            }
                        )
                except ImportError:
                    pass

        # Search in figure captions
        for figure in paper.figures:
            if query.lower() in figure.caption.lower():
                results.append(
                    {
                        "type": "figure",
                        "id": figure.figure_id,
                        "caption": figure.caption,
                        "page": figure.page,
                    }
                )

        return results

    def create_benchmark_requirements(
        self,
        paper: ParsedPaper,
        requirement_types: List[str] = None,
    ) -> List[Dict[str, str]]:
        """
        Generate benchmark requirements from a paper.

        Args:
            paper: ParsedPaper object
            requirement_types: Types of requirements to generate

        Returns:
            List of requirement dictionaries
        """
        if requirement_types is None:
            requirement_types = [
                "methodology",
                "implementation",
                "evaluation",
                "visualization",
            ]

        requirements = []

        # Methodology requirements
        if "methodology" in requirement_types:
            for section in paper.sections:
                if any(
                    kw in section.title.lower()
                    for kw in ["method", "approach", "model"]
                ):
                    requirements.append(
                        {
                            "criteria": f"Implement the methodology described in '{section.title}'",
                            "source": section.title,
                            "evidence_section": section.content[:500],
                        }
                    )

        # Implementation requirements from figures
        if "implementation" in requirement_types:
            for figure in paper.figures:
                if any(
                    kw in figure.caption.lower()
                    for kw in ["architecture", "pipeline", "flow"]
                ):
                    requirements.append(
                        {
                            "criteria": f"Implement the architecture shown in {figure.figure_id}: {figure.caption}",
                            "source": figure.figure_id,
                            "evidence_figure": figure.caption,
                        }
                    )

        # Evaluation requirements
        if "evaluation" in requirement_types:
            for section in paper.sections:
                if any(
                    kw in section.title.lower()
                    for kw in ["experiment", "result", "evaluation"]
                ):
                    requirements.append(
                        {
                            "criteria": f"Reproduce the evaluation approach from '{section.title}'",
                            "source": section.title,
                            "evidence_section": section.content[:500],
                        }
                    )

        # Visualization requirements from figures
        if "visualization" in requirement_types:
            for figure in paper.figures:
                if any(
                    kw in figure.caption.lower()
                    for kw in ["plot", "graph", "chart", "curve"]
                ):
                    requirements.append(
                        {
                            "criteria": f"Generate visualization similar to {figure.figure_id}: {figure.caption}",
                            "source": figure.figure_id,
                            "evidence_figure": figure.caption,
                        }
                    )

        return requirements

    def generate_paper_summary(self, paper: ParsedPaper) -> str:
        """
        Generate a structured summary of the paper.

        Args:
            paper: ParsedPaper object

        Returns:
            Formatted summary string
        """
        summary_parts = [
            f"# {paper.title}",
            f"\n**Pages:** {paper.page_count}",
            f"\n## Abstract\n{paper.abstract}",
            f"\n## Sections ({len(paper.sections)})",
        ]

        for section in paper.sections[:10]:
            summary_parts.append(f"- {section.title} (p.{section.start_page})")

        summary_parts.append(f"\n## Figures ({len(paper.figures)})")
        for figure in paper.figures[:10]:
            summary_parts.append(f"- {figure.figure_id}: {figure.caption[:100]}")

        summary_parts.append(f"\n## Tables ({len(paper.tables)})")
        for table in paper.tables[:10]:
            summary_parts.append(f"- {table.table_id}: {table.caption[:100]}")

        summary_parts.append(f"\n## References ({len(paper.references)})")

        return "\n".join(summary_parts)

    def save_extracted_content(
        self, paper: ParsedPaper, output_path: Optional[str] = None
    ):
        """
        Save extracted paper content to files.

        Args:
            paper: ParsedPaper object
            output_path: Optional output directory
        """
        output_dir = (
            Path(output_path)
            if output_path
            else self.output_dir / Path(paper.file_path).stem
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save summary
        with open(output_dir / "summary.md", "w") as f:
            f.write(self.generate_paper_summary(paper))

        # Save full text
        with open(output_dir / "full_text.txt", "w") as f:
            f.write(paper.full_text)

        # Save structured data
        with open(output_dir / "paper_data.json", "w") as f:
            json.dump(paper.to_dict(), f, indent=2)

        # Save requirements
        requirements = self.create_benchmark_requirements(paper)
        with open(output_dir / "requirements.json", "w") as f:
            json.dump({"requirements": requirements}, f, indent=2)

        logger.info(f"Saved paper content to {output_dir}")
        return output_dir


def create_research_benchmark(
    papers_dir: str,
    output_dir: str,
    model=None,
) -> Dict[str, Any]:
    """
    Create a benchmark from a directory of research papers.

    Args:
        papers_dir: Directory containing PDF papers
        output_dir: Directory for benchmark output
        model: Optional CAMEL model for multimodal analysis

    Returns:
        Benchmark metadata dictionary
    """
    toolkit = ResearchPaperToolkit(model=model, output_dir=output_dir)

    papers_path = Path(papers_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    benchmark = {
        "name": "Research Paper Benchmark",
        "papers": [],
        "total_requirements": 0,
    }

    for pdf_file in papers_path.glob("*.pdf"):
        logger.info(f"Processing: {pdf_file.name}")

        try:
            paper = toolkit.read_paper(str(pdf_file))
            paper_dir = toolkit.save_extracted_content(paper)

            # Analyze figures if model available
            if model:
                for figure in paper.figures[:5]:  # Limit to 5 figures
                    toolkit.analyze_figure(figure)

            requirements = toolkit.create_benchmark_requirements(paper)

            benchmark["papers"].append(
                {
                    "file": pdf_file.name,
                    "title": paper.title,
                    "pages": paper.page_count,
                    "figures": len(paper.figures),
                    "tables": len(paper.tables),
                    "requirements": len(requirements),
                    "output_dir": str(paper_dir),
                }
            )

            benchmark["total_requirements"] += len(requirements)

        except Exception as e:
            logger.error(f"Error processing {pdf_file.name}: {e}")
            benchmark["papers"].append(
                {
                    "file": pdf_file.name,
                    "error": str(e),
                }
            )

    # Save benchmark metadata
    with open(output_path / "benchmark_metadata.json", "w") as f:
        json.dump(benchmark, f, indent=2)

    return benchmark
