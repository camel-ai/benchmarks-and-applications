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
Toolkits for CAMEL-based Agent-as-a-Judge.

Provides specialized tools for file reading, code search, trajectory analysis,
AST parsing, multimodal analysis, research paper parsing, and more.
"""

from camel.camel_as_a_judge.toolkits.judge_toolkit import JudgeToolkit
from camel.camel_as_a_judge.toolkits.file_toolkit import FileToolkit
from camel.camel_as_a_judge.toolkits.search_toolkit import CodeSearchToolkit
from camel.camel_as_a_judge.toolkits.graph_toolkit import GraphToolkit, Tag
from camel.camel_as_a_judge.toolkits.text_retrieve_toolkit import TextRetrieveToolkit
from camel.camel_as_a_judge.toolkits.multimodal_toolkit import MultimodalToolkit
from camel.camel_as_a_judge.toolkits.research_paper_toolkit import (
    ResearchPaperToolkit,
    ParsedPaper,
    PaperSection,
    PaperFigure,
    PaperTable,
    create_research_benchmark,
)

__all__ = [
    "JudgeToolkit",
    "FileToolkit",
    "CodeSearchToolkit",
    "GraphToolkit",
    "Tag",
    "TextRetrieveToolkit",
    "MultimodalToolkit",
    "ResearchPaperToolkit",
    "ParsedPaper",
    "PaperSection",
    "PaperFigure",
    "PaperTable",
    "create_research_benchmark",
]
