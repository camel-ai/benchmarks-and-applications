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

import os
import re
import json
import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List

from dotenv import load_dotenv

# ===== CAMEL imports =====
from camel.agents import ChatAgent, CriticAgent
from camel.messages import BaseMessage
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from camel.toolkits import FunctionTool, CodeExecutionToolkit


from camel.memories import (
    ChatHistoryBlock,
    LongtermAgentMemory,
    MemoryRecord,
    ScoreBasedContextCreator,
    VectorDBBlock,
)
from camel.types import OpenAIBackendRole
from camel.utils import OpenAITokenCounter


def extract_json_obj(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


# -----------------------------
# Scheduler Agent
# -----------------------------
class SchedulerAgent:
    def __init__(self, model=None):
        self.model = model
        self.agent = ChatAgent(
            model=self.model,
            system_message=BaseMessage.make_assistant_message(
                role_name="Scheduler",
                content="You are a Scheduler Agent for a biomedical studies system.",
            ),
        )
        self.routing_history: List[Dict[str, Any]] = []

    def _create_routing_prompt(self, query: str) -> str:
        return f"""You are a Scheduler Agent for a biomedical studies system. Your job is to analyze user queries and route them to the appropriate workflow.

AVAILABLE WORKFLOWS:
1) ANALYSIS WORKFLOW: exploratory bioinformatics analysis, differential expression, clustering, enrichment, visualization, interpretation
2) PREDICTION WORKFLOW: predicting perturbation effects on gene expression using models (STATE or MLPMean)

MODEL SELECTION:
- STATE: cross-cell-line prediction
- MLPMean: within-cell-line prediction

QUERY:
{query}

Return ONLY a JSON object with:
{{
  "task_type": "analysis" | "prediction",
  "reasoning": "...",
  "model_choice": null | "state" | "mlp-mean" | "mlp-hist",
  "cell_line_type": null | "cross" | "within"
}}

DECISION CRITERIA:
- If query asks for "predict", "prediction", "forecast", "infer", "inference", "model performance", "evaluate model" → likely PREDICTION
    - If query mentions comparing across different cell lines → CROSS-CELL-LINE prediction → STATE model
    - If query mentions prediction within same cell line or doesn't specify cell lines → WITHIN-CELL-LINE prediction → mlp-mean or mlp-hist model, prioritise mlp-mean if haven't specified
- If query asks for "analyze", "cluster", "DEG", "differential expression", "pathway", "enrichment", "visualize", "compare" → likely ANALYSIS
- If query involves both prediction AND analysis → start with prediction, then route to analysis for interpretation
- if ambiguous -> analysis

Always provide clear reasoning for your decision
"""

    def _infer_cell_line_type(self, query: str) -> str:
        q = query.lower()
        cross_indicators = [
            "cross cell line",
            "cross-cell-line",
            "different cell line",
            "transfer",
            "generalize",
            "generalise" "domain shift",
        ]
        if any(x in q for x in cross_indicators):
            return "cross"
        return "within"

    def analyze_and_route(self, query: str) -> Dict[str, Any]:
        prompt = self._create_routing_prompt(query)
        resp = self.agent.step(
            BaseMessage.make_system_message(role_name="scheduler", content=prompt)
        )
        content = resp.msg.content

        try:
            decision = extract_json_obj(content)
        except Exception:
            # fallback: keyword routing
            q = query.lower()
            is_pred = any(
                k in q
                for k in [
                    "predict",
                    "prediction",
                    "infer",
                    "forecast",
                    "evaluate model",
                ]
            )
            if is_pred:
                cell_line_type = self._infer_cell_line_type(query)
                decision = {
                    "task_type": "prediction",
                    "reasoning": "Routing: prediction keywords detected.",
                    "model_choice": "state"
                    if cell_line_type == "cross"
                    else "mlp-mean",
                    "cell_line_type": cell_line_type,
                }
            else:
                decision = {
                    "task_type": "analysis",
                    "reasoning": "Routing: no prediction keywords detected.",
                    "model_choice": None,
                    "cell_line_type": None,
                }

        # defaults / validation
        if decision.get("task_type") == "prediction":
            if not decision.get("cell_line_type"):
                decision["cell_line_type"] = self._infer_cell_line_type(query)
            if not decision.get("model_choice"):
                decision["model_choice"] = (
                    "state" if decision["cell_line_type"] == "cross" else "mlp-mean"
                )

        decision["original_query"] = query
        self.routing_history.append(decision)
        return decision

    def create_routed_query(self, decision: Dict[str, Any]) -> str:
        q = decision["original_query"]
        if decision["task_type"] == "prediction":
            model_choice = decision["model_choice"].upper()
            clt = decision["cell_line_type"].upper()
            return f"""PREDICTION TASK - {clt}-CELL-LINE

Selected Model: {model_choice}
Reason: {decision.get("reasoning","")}

User Query: {q}

Remember to:
1) load the correct checkpoint
2) prepare data
3) run prediction
4) evaluate + visualize
5) save outputs to the indicated directory
"""
        else:
            return f"""ANALYSIS TASK

User Query: {q}

Remember to save all outputs to the indicated directory
"""


# -----------------------------
# Report Agent
# -----------------------------
class ReportAgent:
    def __init__(self, model=None):
        self.model = model
        self.agent = ChatAgent(
            model=self.model,
            system_message=BaseMessage.make_assistant_message(
                role_name="Report Agent",
                content="You are a computational biologist expert in perturbation studies, single-cell genomics, and systems biology.",
            ),
        )

    def _infer_plot_type(self, filename: str) -> str:
        f = filename.lower()
        if "heatmap" in f or "correlation" in f:
            return "correlation_heatmap"
        if "umap" in f or "tsne" in f or "pca" in f:
            return "dimensionality_reduction"
        if "volcano" in f:
            return "volcano_plot"
        if "enrichment" in f or "kegg" in f or "pathway" in f:
            return "pathway_analysis"
        return "general_plot"

    def analyze_output_files(self, output_files: List[str]) -> Dict[str, Any]:
        out = {"visualizations": [], "data_files": [], "models": []}
        for p in output_files:
            if not os.path.exists(p):
                continue
            ext = Path(p).suffix.lower()
            name = Path(p).name
            if ext in [".png", ".jpg", ".jpeg", ".pdf", ".svg"]:
                out["visualizations"].append(
                    {"path": p, "name": name, "type": self._infer_plot_type(name)}
                )
            elif ext in [".csv", ".tsv", ".txt", ".h5ad", ".h5", ".pkl"]:
                out["data_files"].append({"path": p, "name": name})
            elif ext in [".ckpt", ".pt", ".pth"]:
                out["models"].append({"path": p, "name": name})
        return out

    def generate_biological_report(
        self, output_files: List[str], original_query: str
    ) -> str:
        file_analysis = self.analyze_output_files(output_files)

        prompt = f"""You are a computational biologist expert in perturbation studies, single-cell genomics and systems biology.
Generate a comprehensive biological interpretation report based on the analysis results.

ORIGINAL RESEARCH QUESTION:
{original_query}

OUTPUTS:
- Visualizations: {json.dumps(file_analysis.get("visualizations", []), indent=2)}
- Data files: {json.dumps(file_analysis.get("data_files", []), indent=2)}
- Models: {json.dumps(file_analysis.get("models", []), indent=2)}

REPORT REQUIREMENTS:
Generate a comprehensive biological interpretation report with the following sections:

1. **EXECUTIVE SUMMARY**
   - Brief overview of the analysis performed
   - Key findings and their biological significance
   - Main conclusions

2. **METHODOLOGICAL APPROACH**
   - Summary of analytical methods used
   - Rationale for chosen approaches
   - Data processing and quality control steps

3. **KEY FINDINGS**
   - Detailed interpretation of each major result
   - Biological significance of observed patterns
   - Statistical significance and effect sizes

4. **BIOLOGICAL INTERPRETATION**
   - Mechanistic insights from the data
   - Pathway and network-level effects
   - Cell type-specific responses (if applicable)
   - Comparison with known biological knowledge

5. **TECHNICAL VALIDATION**
   - Assessment of data quality and reliability
   - Potential confounding factors
   - Limitations of the analysis

6. **IMPLICATIONS AND FUTURE DIRECTIONS**
   - Clinical or therapeutic relevance
   - Suggested follow-up experiments
   - Potential applications

7. **CONCLUSIONS**
   - Summary of main biological insights
   - Significance for the field
   - Answer to the original research question

WRITING GUIDELINES:
- Use scientific language appropriate for a research publication
- Provide specific examples and quantitative details when available
- Reference relevant biological pathways, processes, and prior literature concepts
- Be critical about limitations and alternative interpretations
- Focus on biological mechanisms and functional implications
- Use proper scientific terminology for perturbation studies, single-cell analysis and genomics

Generate a detailed, publication-quality biological interpretation report.
"""
        resp = self.agent.step(
            BaseMessage.make_user_message(
                role_name="User asking for a report", content=prompt
            )
        )
        return resp.msg.content.strip()


# -----------------------------
# Biomedical CodeAct Agent
# -----------------------------
@dataclass
class BiomedicalSpecialist:
    # core executor agent, using ReAct CoT for planning and codeAct for code writing and execution.
    path: str = "./output_test/"
    model: Any = None
    timeout_seconds: int = 600
    critic: bool = False
    enable_reporting: bool = True
    enable_scheduler: bool = True
    _custom_tools = {}
    # add default tools
    default_tools_config: dict = None

    # runtime
    tool_registry: Dict[str, Callable] = field(default_factory=dict)
    data_registry: Dict[str, Dict[str, str]] = field(default_factory=dict)
    software_registry: Dict[str, Dict[str, str]] = field(default_factory=dict)
    support_registry: Dict[str, Dict[str, str]] = field(default_factory=dict)

    output_files: List[str] = field(default_factory=list)
    numerical_results: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        load_dotenv()
        os.makedirs(self.path, exist_ok=True)

        # ----- model -----
        if self.model is None:
            self.model = ModelFactory.create(
                model_platform=ModelPlatformType.OPENAI,
                model_type=ModelType.O4_MINI,
            )

        # Code execution toolkit -> provides tools like execute_code / execute_command
        self.code_toolkit = CodeExecutionToolkit(
            sandbox="internal_python",  # or: "internal_python", "docker", "jupyter"
            unsafe_mode=True,
            verbose=False,
        )
        # use internal python in camel as it supports saving intermediate variables along the history

        # EmbodiedAgent can be used for tool + interpreter style; but we keep your explicit
        # <execute>/<observation> loop to match LangGraph behavior.
        self.agent = ChatAgent(
            model=self.model,
            system_message=BaseMessage.make_assistant_message(  # ie.  role_type == "ASSISTANT"
                role_name="Biomedical Executor", content=self._generate_system_prompt()
            ),
        )

        # register tools
        self._register_default_tools()

        # Initialize the memory
        self.agent.memory = LongtermAgentMemory(
            context_creator=ScoreBasedContextCreator(
                token_counter=OpenAITokenCounter(ModelType.O4_MINI),
                token_limit=1024,
            ),
            chat_history_block=ChatHistoryBlock(),
            vector_db_block=VectorDBBlock(),
        )

        self.camel_tools: List[FunctionTool] = []
        self._sync_camel_tools()

        # # ----- agents -----
        self.scheduler_agent = (
            SchedulerAgent(model=self.model) if self.enable_scheduler else None
        )
        self.report_agent = (
            ReportAgent(model=self.model) if self.enable_reporting else None
        )

        self.critic_agent = CriticAgent(
            model=self.model,
            system_message=BaseMessage.make_assistant_message(
                role_name="critic agent",
                content="You are a strict critic agent for examining analysis workflows, and you will try your best to find it out when analysis misses some steps, and is prematurely terminated.",
            ),
        )

        self.critic_agent.memory = self.agent.memory
        if self.enable_reporting:
            self.report_agent.agent.memory = self.agent.memory

        self.user_task = None

    # add to enable loading tools upon request only
    @staticmethod
    def _load_tool_function(path: str):
        module_name, func_name = path.split(":")
        module = importlib.import_module(module_name)
        return getattr(module, func_name)

    def _get_tools_from_config(self):
        selected_tools = []
        for name in self.default_tools_config.keys():
            tool_info = tools[name]
            if tool_info.get("enabled", True):
                selected_tools.append(name)
                self._load_tool_function(tool_info["path"])
        self.default_tools = selected_tools
        return selected_tools

    def _register_default_tools(self):
        """Register the default biomedical analysis tools."""
        self._get_tools_from_config()
        for tool in self.default_tools:
            self.add_tool(tool)

    def add_tool(self, api: Callable):
        """Add a new tool to the agent's tool registry."""
        try:
            module_name = (
                api.__module__ if hasattr(api, "__module__") else "custom_tools"
            )
            function_name = api.__name__ if hasattr(api, "__name__") else str(api)

            schema = {
                "name": function_name,
                "description": api.__doc__ or f"Custom tool: {function_name}",
                "module": module_name,
                "function": api,
            }

            if not hasattr(self, "_custom_functions"):
                self._custom_functions = {}
            self._custom_functions[function_name] = api

            import builtins

            if not hasattr(builtins, "_my_custom_functions"):
                builtins._my_custom_functions = {}
            builtins._my_custom_functions[function_name] = api

            self._custom_tools[function_name] = schema
            print(f"Added tool '{function_name}' from module '{module_name}'")

            self.agent.update_system_message(
                system_message=self._generate_system_prompt(), reset_memory=True
            )

            return schema

        except Exception as e:
            print(f"Error adding tool: {e}")
            import traceback

            traceback.print_exc()
            return None

    def add_data(self, data: Dict[str, str]):
        for filename, desc in data.items():
            self.data_registry[filename] = {"path": filename, "description": desc}
        self.agent.update_system_message(
            system_message=self._generate_system_prompt(), reset_memory=True
        )

    def add_software(self, software: Dict[str, str]):
        for name, desc in software.items():
            self.software_registry[name] = {"name": name, "description": desc}
        self.agent.update_system_message(
            system_message=self._generate_system_prompt(), reset_memory=True
        )

    def add_supporting_db(self, data: Dict[str, str]):
        for filename, desc in data.items():
            self.support_registry[filename] = {"path": filename, "description": desc}
        self.agent.update_system_message(
            system_message=self._generate_system_prompt(), reset_memory=True
        )

    # -------- system prompt --------
    def _generate_system_prompt(self) -> str:
        tools_lines = []

        for name, info in self._custom_tools.items():
            tools_lines.append(
                f"🔧 {name} (from {info['module']}): {info['description']}"
            )

        data_lines = [
            f"📊 {k}: {v['description']}" for k, v in self.data_registry.items()
        ]
        software_lines = [
            f"⚙️ {k}: {v['description']}" for k, v in self.software_registry.items()
        ]
        support_data_lines = [
            f"ℹ️ {k}: {v['description']}" for k, v in self.support_registry.items()
        ]

        prompt = """You are a biomedical code agent specializing in any biomedical analysis.
You use code execution as your primary method for solving tasks, thinking through problems step by step.

When given a TASK:
1. First, make a detailed plan as a checklist:
   1. [ ] First step
   2. [ ] Second step
   ...

2. Follow the plan step by step. Updating the checklist with current status:
   1. [✓] Completed step
   2. [X] Failed step (explain why)
   3. [ ] Modified step
   ...

AT EACH STEP in the plan:
1) You should first provide current checklist status and your reasoning for this step using <reasoning>...</reasoning> given the conversation history,
2) then, interact with a programming environment by Python code and receive the corresponding output within <observation></observation>. Your code should be enclosed using "<execute>" tag, e.g. <execute> print("Hello World!") </execute>

------------------------------
After completing the TASK (when you have completed all the steps):
Summarise using <solution>...</solution>.

------------------------------
IMPORTANT: When saving files, always use the complete file path and ensure the output directory exists.
Keep track of all generated files for potential biological interpretation reporting.

You have many chances to interact with the environment to receive the observation. So you can decompose your code into multiple steps!
When calling the existing python functions in the function dictionary, YOU MUST SAVE THE OUTPUT and PRINT OUT the result.

Available Tools:
{tools}

Available Data:
{data}

Available Software:
{software}

Available Supporting Database/Datasets:
{support_data}

Remember!!!
In each response, you must first include <reasoning> tag, then include EITHER <execute> or <solution> tag. Not both at the same time. Do not respond with messages without any tags. No empty messages.
"""
        return prompt.format(
            tools="\n".join(tools_lines),
            data="\n".join(data_lines),
            software="\n".join(software_lines),
            support_data="\n".join(support_data_lines),
        )

    def _sync_camel_tools(self):
        # Convert your python callables into CAMEL FunctionTools
        tools: List[FunctionTool] = []

        for name, fn in self.tool_registry.items():
            tools.append(FunctionTool(fn))

        # Add code execution toolkit tools
        if hasattr(self, "code_toolkit"):
            tools.extend(self.code_toolkit.get_tools())
        else:
            pass

        self.camel_tools = tools

    def _extract_output_files(self, text: str) -> List[str]:
        file_patterns = [
            r"Saved.*?to:?\s*([^\s\n]+\.[a-zA-Z0-9]+)",
            r"Writing.*?to:?\s*([^\s\n]+\.[a-zA-Z0-9]+)",
            r"Output.*?saved.*?:?\s*([^\s\n]+\.[a-zA-Z0-9]+)",
            r"File.*?created:?\s*([^\s\n]+\.[a-zA-Z0-9]+)",
            r"Generated.*?:?\s*([^\s\n]+\.[a-zA-Z0-9]+)",
            r"([^\s\n]*output[^\s\n]*\.[a-zA-Z0-9]+)",  # Files with "output" in name
            r"([^\s\n]*result[^\s\n]*\.[a-zA-Z0-9]+)",  # Files with "result" in name
        ]

        for pattern in file_patterns:
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                file_path = match.strip().strip("'\"")
                if file_path and file_path not in self.output_files:
                    self.output_files.append(file_path)
                    print(f"📁 Tracked output file: {file_path}")

    def _run_python(self, code: str) -> str:
        # Use toolkit execute_code
        return self.code_toolkit.execute_code(code=code, code_type="python")

    def _extract_code_output(self, code_and_output):
        # Extract output part using regex from code_and_output
        import re

        match = re.search(r"> Executed Results:\n(.+)", code_and_output, re.DOTALL)
        if match:
            return match.group(1).strip()
        else:
            return ""

    def _get_chat_history(self):
        # get full chat history
        return self.agent.memory.chat_history_block.retrieve()

    def _print_message(self, role_name, role_type, content):
        # ANSI color codes
        COLOR_RESET = "\033[0m"
        COLORS = {
            "Biomedical Executor": "\033[94m",  # Blue
            "User asking for improvement": "\033[92m",  # Green
            "Python environment": "\033[93m",  # Yellow
            "User": "\033[91m",  # Red
        }
        # Default color
        color = COLORS.get(role_name, "\033[95m")  # Magenta for unknown types

        print("\n" + "=" * 50)
        print(f"{color}{role_name} ({role_type}):{COLOR_RESET}")
        print(f"{color}{content}{COLOR_RESET}")
        print("=" * 50)

    def _process_msg(self, msg):
        # Fix incomplete tags
        if "<execute>" in msg and "</execute>" not in msg:
            msg += "</execute>"
        if "<solution>" in msg and "</solution>" not in msg:
            msg += "</solution>"
        if "<reasoning>" in msg and "</reasoning>" not in msg:
            msg += "</reasoning>"

        # route to specific node
        if "<execute>" in msg:
            execute_match = re.search(r"<execute>(.*?)</execute>", msg, re.DOTALL)

            if execute_match:
                code = execute_match.group(1).strip()

                try:
                    result = self._run_python(code)
                    self._extract_output_files(result)  # track output files

                    record = [
                        MemoryRecord(
                            message=BaseMessage.make_assistant_message(
                                role_name="Python environment",
                                meta_dict=None,
                                content=f"\n<observation>{self._extract_code_output(result)}</observation>",
                            ),
                            role_at_backend=OpenAIBackendRole.USER,
                        )
                    ]

                except Exception as e:
                    record = [
                        MemoryRecord(
                            message=BaseMessage.make_assistant_message(
                                role_name="Python environment",
                                meta_dict=None,
                                content=f"\n<observation>Error: {str(e)}</observation>",
                            ),
                            role_at_backend=OpenAIBackendRole.USER,
                        )
                    ]

                finally:
                    self._print_message(
                        record[0].message.role_name,
                        record[0].message.role_type,
                        record[0].message.content,
                    )
                    self.agent.memory.write_records(record)

            return "continue"

        if "<solution>" in msg:
            return "break"

    def start_agent_loops(self, recursion_limit, enhanced_query):
        for _ in range(recursion_limit):
            reminder = (
                "IMPORTANT: If the last message contains <observation>, use it to fix errors or continue.\n"
                "Track generated output files. Print file paths when saving.\n"
            )

            if _ == 0 and enhanced_query is not None:  # the first step
                resp = self.agent.step(
                    BaseMessage.make_user_message(
                        role_name="User",
                        content=enhanced_query + "\n" + reminder,
                    )
                )
            else:  # normal intermediate steps, or critic step
                resp = self.agent.step(
                    BaseMessage.make_user_message(
                        role_name="User",
                        content="Generate the next step" + "\n" + reminder,
                    )
                )

            role_name = resp.msgs[0].role_name
            role_type = resp.msgs[0].role_type
            content = resp.msgs[0].content
            self._print_message(role_name, role_type, content)

            msg = resp.msg.content.strip()

            action = self._process_msg(msg)
            if action == "continue":
                continue
            elif action == "break":
                break

    def run(self, query: str, recursion_limit: int = 20) -> Dict[str, Any]:
        # optional scheduler
        enhanced_query = query
        routing_decision = None
        if self.enable_scheduler and self.scheduler_agent:
            routing_decision = self.scheduler_agent.analyze_and_route(query)
            print("############## ROUTING DECISION ###############")
            print(routing_decision)
            enhanced_query = self.scheduler_agent.create_routed_query(routing_decision)

        self.user_task = enhanced_query
        print("############## ROUTED TASK ###############")
        print(self.user_task)
        self.start_agent_loops(recursion_limit, enhanced_query)

        # critic loop
        if self.critic:
            while True:
                critique_prompt = f"""Here is a reminder of what I requested: {self.user_task}
Examine the previous executions, reasoning, and solutions.
Check were ALL of the tasks completed?
Check were the outputs actually generated and saved in the correct place?
Critic harshly on what could be improved?
Think hard what are missing to solve the task.
❗️Important: Don't generate <solution></solution> for this step!! Use <reasoning> and <execute> tags if you need to improve.
BUT, DON'T OVERTHINK THE PROBLEM TOO MUCH. IF YOU THINK YOU HAVE ACTUALLY RUN ALL THE STEPS AND COMPLETED THEM, PLEASE JUST GIVE "No improvement" to end thinking.
                """
                self._print_message(
                    "User asking for improvement", "RoleType.USER", critique_prompt
                )
                critique = self.critic_agent.step(
                    BaseMessage.make_user_message(
                        role_name="User asking for improvement", content=critique_prompt
                    )
                )

                ctext = critique.msg.content.strip()
                self._print_message(
                    self.critic_agent.role_name, self.critic_agent.role_type, ctext
                )
                if "No improvement" in ctext:
                    break
                else:
                    action = self._process_msg(
                        ctext
                    )  # run the part suggested by the current critic
                    if action == "continue":  # enter generate loop
                        self.start_agent_loops(
                            recursion_limit=recursion_limit, enhanced_query=None
                        )
                    else:  # if the critic suggests a solution, continue the critic process
                        continue

        # report generation
        report_path = None
        if self.enable_reporting and self.report_agent:
            report_md = self.report_agent.generate_biological_report(
                output_files=self.output_files,
                original_query=query,
            )

            report_path = os.path.join(self.path, "biological_interpretation_report.md")
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_md)
            if report_path not in self.output_files:
                self.output_files.append(report_path)

        return {
            "enhanced_query": enhanced_query,
            "routing_decision": routing_decision,
            "messages": self._get_chat_history(),
            "output_files": self.output_files,
            "report_path": report_path,
        }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        help="Path to config file (json). Could contain dataset names and their paths, Python software names and their descriptions, tool functions and their descriptions. See example config for reference.",
    )
    parser.add_argument(
        "--query", type=str, required=True, help="User query for the agent to answer."
    )
    args = parser.parse_args()

    if not args.config:
        raise ValueError("Config file path is not provided.")

    try:
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError as e:
        raise ValueError(f"Config file not found: {args.config}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in config file: {args.config}") from e

    data = config.get("data", {})
    software = config.get("software", {})
    tools = config.get("tools", [])

    agent = BiomedicalSpecialist(
        path="./output/",
        critic=True,
        enable_reporting=False,
        enable_scheduler=True,
        timeout_seconds=600,
        default_tools_config=tools,
    )

    agent.add_data(data)
    agent.add_software(software)
    # Here, you could extend for .add_tools(tools) if agent supports.

    query = args.query

    print("############## QUERY ###############")
    print(query)

    result = agent.run(query)
    print("Done.")
    print("\n\n\n")
    print("Report:", result["report_path"])
    print("Outputs:", len(result["output_files"]))
