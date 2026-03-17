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
from camel.camel_as_a_judge.config import JudgeConfig
from camel.camel_as_a_judge.judge import CamelJudgeAgent, create_camel_judge

# Agents
from camel.camel_as_a_judge.agents.judge_agent import JudgeAgent
from camel.camel_as_a_judge.agents.planner_agent import PlannerAgent
from camel.camel_as_a_judge.agents.locator_agent import LocatorAgent
from camel.camel_as_a_judge.agents.evidence_agent import EvidenceCollectorAgent

# Toolkits
from camel.camel_as_a_judge.toolkits.judge_toolkit import JudgeToolkit
from camel.camel_as_a_judge.toolkits.file_toolkit import FileToolkit
from camel.camel_as_a_judge.toolkits.search_toolkit import (
    CodeSearchToolkit,
    TrajectorySearchToolkit,
)
from camel.camel_as_a_judge.toolkits.graph_toolkit import GraphToolkit, Tag
from camel.camel_as_a_judge.toolkits.text_retrieve_toolkit import TextRetrieveToolkit
from camel.camel_as_a_judge.toolkits.multimodal_toolkit import MultimodalToolkit
from camel.camel_as_a_judge.toolkits.research_paper_toolkit import (
    ResearchPaperToolkit,
    ParsedPaper,
    create_research_benchmark,
)

# Workforce
from camel.camel_as_a_judge.workforce.judge_workforce import JudgeWorkforce

# Models
from camel.camel_as_a_judge.models.model_factory import create_model, get_model_manager

# Utils
from camel.camel_as_a_judge.utils.cost import Cost
from camel.camel_as_a_judge.utils.memory import Memory
from camel.camel_as_a_judge.utils.statistics import Statistics

__all__ = [
    # Main interface
    "CamelJudgeAgent",
    "create_camel_judge",
    "JudgeConfig",
    # Agents
    "JudgeAgent",
    "PlannerAgent",
    "LocatorAgent",
    "EvidenceCollectorAgent",
    # Toolkits
    "JudgeToolkit",
    "FileToolkit",
    "CodeSearchToolkit",
    "TrajectorySearchToolkit",
    "GraphToolkit",
    "Tag",
    "TextRetrieveToolkit",
    "MultimodalToolkit",
    "ResearchPaperToolkit",
    "ParsedPaper",
    "create_research_benchmark",
    # Workforce
    "JudgeWorkforce",
    # Models
    "create_model",
    "get_model_manager",
    # Utils
    "Cost",
    "Memory",
    "Statistics",
]

__version__ = "0.1.0"
