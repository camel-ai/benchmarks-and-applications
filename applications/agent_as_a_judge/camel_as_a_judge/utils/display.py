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
Display utilities for CAMEL-based Agent-as-a-Judge.
"""

import io
from pathlib import Path
from typing import Dict, Any, Optional

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.tree import Tree
from rich.markdown import Markdown


console = Console()


def display_judgment(
    criteria: str,
    satisfied: bool,
    reason: str,
) -> str:
    """
    Display a judgment result in a formatted panel.

    Args:
        criteria: The evaluated criteria
        satisfied: Whether the criteria was satisfied
        reason: The reasoning for the judgment

    Returns:
        Formatted string representation
    """
    status_icon = "+" if satisfied else "x"
    status_text = "SATISFIED" if satisfied else "UNSATISFIED"

    criteria_md = f"**Criteria**\n{criteria}"
    satisfied_md = f"**Result**: [{status_icon}] {status_text}"
    reason_md = f"**Reason**\n{reason}"

    panel_content = f"{criteria_md}\n\n---\n\n{satisfied_md}\n\n---\n\n{reason_md}"

    panel = Panel(
        Markdown(panel_content),
        title="Judgment Result",
        border_style="bold cyan" if satisfied else "bold red",
        title_align="center",
        padding=(1, 2),
    )

    with io.StringIO() as buf:
        temp_console = Console(file=buf, width=80, record=True)
        temp_console.print(panel)
        return buf.getvalue()


def display_tree(
    structure: Dict[str, Any],
    workspace_path: Optional[str] = None,
    max_depth: int = 3,
) -> str:
    """
    Display a directory structure as a tree.

    Args:
        structure: Dictionary representing the directory structure
        workspace_path: Optional workspace path for the header
        max_depth: Maximum depth to display

    Returns:
        Formatted string representation
    """

    def add_branch(tree: Tree, struct: Dict, depth: int = 0):
        if depth >= max_depth:
            return

        for key, value in sorted(struct.items()):
            if isinstance(value, dict):
                branch = tree.add(f"[bold blue]{key}/[/bold blue]")
                add_branch(branch, value, depth + 1)
            else:
                tree.add(f"[white]{key}[/white]")

    root_name = Path(workspace_path).name if workspace_path else "Project"
    tree = Tree(f"[bold magenta]{root_name}/[/bold magenta]")
    add_branch(tree, structure)

    with io.StringIO() as buf:
        temp_console = Console(file=buf, width=80, record=True)
        temp_console.print(tree)
        return buf.getvalue()


def print_summary(
    results: list,
    title: str = "Evaluation Summary",
):
    """
    Print a summary table of evaluation results.

    Args:
        results: List of evaluation results
        title: Title for the summary
    """
    table = Table(title=title)
    table.add_column("Requirement", style="cyan", width=50)
    table.add_column("Status", justify="center", width=12)

    satisfied_count = 0
    for result in results:
        criteria = result.get("criteria", "Unknown")[:47] + "..."
        satisfied = result.get("satisfied", False)
        status = "[green]SATISFIED[/green]" if satisfied else "[red]UNSATISFIED[/red]"
        table.add_row(criteria, status)
        if satisfied:
            satisfied_count += 1

    console.print(table)
    console.print(f"\nTotal: {satisfied_count}/{len(results)} requirements satisfied")
