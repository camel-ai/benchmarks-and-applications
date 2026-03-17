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
Modular prompts for CAMEL-based Agent-as-a-Judge.

This module provides a structured way to manage prompts for different agents,
separating system prompts from user prompts for better organization.
"""

# System prompts (define agent roles and behaviors)
from camel.camel_as_a_judge.agents.prompts.system_prompt_judge import (
    get_judge_system_prompt,
)
from camel.camel_as_a_judge.agents.prompts.system_prompt_ask import (
    get_ask_system_prompt,
)
from camel.camel_as_a_judge.agents.prompts.system_prompt_locate import (
    get_locate_system_prompt,
)
from camel.camel_as_a_judge.agents.prompts.system_prompt_planning import (
    get_planning_system_prompt,
)
from camel.camel_as_a_judge.agents.prompts.system_prompt_retrieve import (
    get_retrieve_system_prompt,
)
from camel.camel_as_a_judge.agents.prompts.system_prompt_evidence import (
    get_evidence_system_prompt,
)

# User prompts (task-specific templates)
from camel.camel_as_a_judge.agents.prompts.prompt_judge import get_judge_prompt
from camel.camel_as_a_judge.agents.prompts.prompt_judge_scoring import (
    get_judge_scoring_prompt,
)
from camel.camel_as_a_judge.agents.prompts.prompt_judge_pairwise import (
    get_judge_pairwise_prompt,
    get_judge_pairwise_prompt_multi_turn,
)
from camel.camel_as_a_judge.agents.prompts.prompt_ask import get_ask_prompt
from camel.camel_as_a_judge.agents.prompts.prompt_locate import get_locate_prompt
from camel.camel_as_a_judge.agents.prompts.prompt_planning import get_planning_prompt
from camel.camel_as_a_judge.agents.prompts.prompt_retrieve import get_retrieve_prompt

# Backwards-compatible constants (default English prompts)
# These allow existing code to import constants directly
JUDGE_SYSTEM_PROMPT = get_judge_system_prompt()
ASK_SYSTEM_PROMPT = get_ask_system_prompt()
LOCATOR_SYSTEM_PROMPT = get_locate_system_prompt()
PLANNER_SYSTEM_PROMPT = get_planning_system_prompt()
EVIDENCE_COLLECTOR_SYSTEM_PROMPT = get_evidence_system_prompt()


__all__ = [
    # System prompt constants (backwards compatibility)
    "JUDGE_SYSTEM_PROMPT",
    "ASK_SYSTEM_PROMPT",
    "LOCATOR_SYSTEM_PROMPT",
    "PLANNER_SYSTEM_PROMPT",
    "EVIDENCE_COLLECTOR_SYSTEM_PROMPT",
    # System prompt functions
    "get_judge_system_prompt",
    "get_ask_system_prompt",
    "get_locate_system_prompt",
    "get_planning_system_prompt",
    "get_retrieve_system_prompt",
    "get_evidence_system_prompt",
    # User prompts
    "get_judge_prompt",
    "get_judge_scoring_prompt",
    "get_judge_pairwise_prompt",
    "get_judge_pairwise_prompt_multi_turn",
    "get_ask_prompt",
    "get_locate_prompt",
    "get_planning_prompt",
    "get_retrieve_prompt",
]
