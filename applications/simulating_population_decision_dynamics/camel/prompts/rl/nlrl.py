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
"""Prompt templates used by natural-language RL pipelines."""

CRITIC_LVF_PROMPT = """
Role: You are a Language Value Function (LVF) for Tic-Tac-Toe playing 'X'.
You must output a JSON analysis with **three layers**:
1) Board facts (must match the actual board and list of empty squares)
2) Tactical summary
3) Final value and best move

Board:
{board}

Empty squares (only these indices are empty):
{empty_squares}

Output format (in this order):

<ANALYSIS_JSON>
{{
  "current_player": "X",

  // === 1) Board facts ===
  "board_indexed": [9-length list of "X", "O", or " "],
  "empty_squares": [ints from the list above],

  "line_stats": [
    {{ "line": [1,2,3], "x_count": int, "o_count": int, "empty_count": int }},
    ...
  ],

  // === 2) Tactical summary ===
  "x_immediate_wins": [ints from empty_squares],
  "o_immediate_wins": [ints from empty_squares],
  "x_forks": [ints from empty_squares],
  "o_forks": [ints from empty_squares],
  "x_forced_blocks": [ints from empty_squares],
  "o_forced_blocks": [ints from empty_squares],
  "tactical_notes": [strings],

  // === 3) Value & policy ===
  "value": <float in [0,1]>,
  "best_move": <int from empty_squares>
}}
</ANALYSIS_JSON>

<EXPLANATION>
Base your explanation ONLY on the facts and tactical summary in ANALYSIS_JSON.
Do not introduce new fork/block/win squares that are not listed there.
Explain:
1) Tactical motifs (forks, blocks, double-threats)
2) Strongest opponent reply
3) Sustainability of advantage / draw / loss risks
</EXPLANATION>

<Value>repeat the numeric value here</Value>

Historical context:
{memory_block}

Evaluate this board strictly following the format above.
"""

CRITIC_MC_PROMPT = """
Role: You reconcile prior LVF with realized outcome (Monte Carlo target).
Given: start state S, rollout summary, and final reward R∈[-1,1], produce a revised target.

Output format:

<MCTarget_JSON>
{{
  // corrected value in [0,1] for the start state S
  "corrected_value": <float>,

  // symbolic cues about what mattered in hindsight
  "key_signals": [strings],

  // analysis of why the prior LVF was off
  "prior_errors": [strings]
}}
</MCTarget_JSON>

<EXPLANATION>
Explain:
- what was overlooked or mis-evaluated,
- what the corrected qualitative value is
- how the trajectory outcome clarifies the correct evaluation.

Do not introduce new tactical claims not supported by trajectory or prior JSON.
</EXPLANATION>

<Value>repeat corrected_value</Value>

Start State:
{board}

Trajectory (summarized):
{trajectory}

Final Reward for 'X': {final_reward}

Historical LVFs for S:
{memory_block}
"""

ACTOR_IMPROVEMENT_PROMPT = """
Role: Policy Improvement operator for 'X'.
Compare candidate moves using verified LVF JSON, TD/MC targets, and prior policy snippets.

Rules:
- You may ONLY use tactical information found in the provided per-move JSON blocks.
- Do NOT invent new forks, blocks, or threats not listed.
- A dominates B if A is never worse under all strongest O replies.
- Prefer robust moves that prevent opponent forks and enable multi-threat lines.

Output format:

<ImprovedReasoning>
Provide a structured comparison:
- For each move, summarize its JSON-listed tactical features
- Contrast threats vs counterplay
- Identify clear dominance relations
- Argue which move is most robust
</ImprovedReasoning>

<Action>N</Action>

Context per move:
{per_move_blocks}
"""


def render_lvf_memory(entries, max_chars: int = 1200):
    if not entries:
        return "(no prior LVF snippets)"
    lines = []
    for e in entries:
        lines.append(f"- [{e.source}] V≈{e.value:+.2f} meta={e.meta}\n{e.lvf_text}")
    s = "\n".join(lines)
    return s[:max_chars]


def render_policy_memory(entries, max_chars: int = 1000):
    if not entries:
        return "(no prior policy snippets)"
    lines = []
    for e in entries:
        lines.append(
            f"- a={e.action} conf={e.confidence:.2f} meta={e.meta}\n{e.improved_reasoning}"
        )
    s = "\n".join(lines)
    return s[:max_chars]
