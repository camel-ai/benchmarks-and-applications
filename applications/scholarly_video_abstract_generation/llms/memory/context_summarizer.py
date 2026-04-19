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
Progressive Context Summarizer -

 CAMEL
， Token
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import logging

from camel.agents import ChatAgent
from camel.memories import ChatHistoryMemory


class ContextSummary(BaseModel):
    """


     CAMEL ：
    - User goals（）
    - Completed tasks（）
    - Tools used（）
    - Discoveries（）
    - Successful approaches（）
    - Key decisions（）
    """

    user_goals: List[str] = Field(default_factory=list, description="")
    completed_tasks: List[str] = Field(default_factory=list, description="")
    tools_used: Dict[str, str] = Field(default_factory=dict, description=" -> ")
    discoveries: List[str] = Field(default_factory=list, description="")
    successful_approaches: List[str] = Field(default_factory=list, description="")
    key_decisions: List[str] = Field(default_factory=list, description="")

    def to_text(self) -> str:
        """（）"""
        parts = []

        if self.user_goals:
            parts.append("**User Goals:**")
            for goal in self.user_goals:
                parts.append(f"  - {goal}")

        if self.completed_tasks:
            parts.append("\n**Completed Tasks:**")
            for task in self.completed_tasks:
                parts.append(f"  - {task}")

        if self.tools_used:
            parts.append("\n**Tools Used:**")
            for tool, reason in self.tools_used.items():
                parts.append(f"  - {tool}: {reason}")

        if self.discoveries:
            parts.append("\n**Key Discoveries:**")
            for discovery in self.discoveries:
                parts.append(f"  - {discovery}")

        if self.successful_approaches:
            parts.append("\n**Successful Approaches:**")
            for approach in self.successful_approaches:
                parts.append(f"  - {approach}")

        if self.key_decisions:
            parts.append("\n**Important Decisions:**")
            for decision in self.key_decisions:
                parts.append(f"  - {decision}")

        return "\n".join(parts)


class ProgressiveContextSummarizer:
    """


    :
    1. ，
    2.
    3. ， Token
    4.

    :
    - Working Memory
    -
    -
    """

    def __init__(
        self,
        summarizer_agent: ChatAgent,
        summary_trigger_threshold: int = 20,
        recent_messages_to_keep: int = 5,
        logger: Optional[logging.Logger] = None,
    ):
        """


        Args:
            summarizer_agent:  Agent（）
            summary_trigger_threshold:
            recent_messages_to_keep:
            logger:
        """
        self.agent = summarizer_agent
        self.threshold = summary_trigger_threshold
        self.recent_keep = recent_messages_to_keep
        self.logger = logger or logging.getLogger(__name__)

        #
        self.previous_summaries: List[ContextSummary] = []

        self.logger.info(
            f"✅ ProgressiveContextSummarizer initialized "
            f"(threshold={self.threshold}, keep_recent={self.recent_keep})"
        )

    def should_summarize(self, chat_history: ChatHistoryMemory) -> bool:
        """


        Args:
            chat_history:

        Returns:

        """
        #
        try:
            messages = chat_history.get_context()
            message_count = len(messages) if isinstance(messages, list) else 0

            should_trigger = message_count >= self.threshold

            if should_trigger:
                self.logger.info(
                    f"🔔 Summary triggered: {message_count} messages "
                    f">= {self.threshold} threshold"
                )

            return should_trigger

        except Exception as e:
            self.logger.warning(f"⚠️  Failed to check if should summarize: {e}")
            return False

    def summarize_context(self, chat_history: ChatHistoryMemory) -> ContextSummary:
        """


        Args:
            chat_history:

        Returns:

        """
        try:
            #
            context = chat_history.get_context()

            # ，
            if isinstance(context, list):
                history_text = "\n".join(
                    [
                        f"{getattr(msg, 'role_name', 'unknown')}: {getattr(msg.message, 'content', '') if hasattr(msg, 'message') else str(msg)}"
                        for msg in context
                    ]
                )
            else:
                history_text = str(context)

            #
            prompt = self._create_summary_prompt(history_text)

            #  Agent （）
            self.logger.info("📝 Generating context summary...")

            # ： summarizer_agent  response_format
            # ， JSON
            try:
                response = self.agent.step(prompt)
                response_text = response.msg.content

                #  ContextSummary
                import json

                summary_data = json.loads(response_text)
                summary = ContextSummary(**summary_data)

            except Exception as parse_error:
                self.logger.warning(
                    f"⚠️  Failed to parse structured output: {parse_error}"
                )
                # ：
                summary = ContextSummary()

            self.logger.info(
                f"✅ Summary generated: {len(summary.completed_tasks)} tasks, "
                f"{len(summary.tools_used)} tools, {len(summary.discoveries)} discoveries"
            )

            #
            self.previous_summaries.append(summary)

            return summary

        except Exception as e:
            self.logger.error(f"❌ Failed to summarize context: {e}")
            import traceback

            traceback.print_exc()
            return ContextSummary()  #

    def compress_history(
        self, chat_history: ChatHistoryMemory, summary: ContextSummary
    ) -> ChatHistoryMemory:
        """
        ， Token

        :
        1.  N （）
        2.
        3.

        Args:
            chat_history:
            summary:

        Returns:

        """
        try:
            #
            messages = chat_history.get_context()

            if not isinstance(messages, list):
                self.logger.warning("⚠️  Cannot compress: messages is not a list")
                return chat_history

            #
            recent_messages = (
                messages[-self.recent_keep :]
                if len(messages) > self.recent_keep
                else messages
            )

            # （ context_creator）
            #  context_creator， ChatHistoryMemory
            if (
                not hasattr(chat_history, "context_creator")
                or chat_history.context_creator is None
            ):
                self.logger.warning(
                    "⚠️  ChatHistoryMemory has no context_creator, cannot create compressed history"
                )
                return chat_history

            new_history = ChatHistoryMemory(
                context_creator=chat_history.context_creator
            )

            # 1. （）
            from camel.messages import BaseMessage
            from camel.types import RoleType, OpenAIBackendRole
            from camel.memories import MemoryRecord

            summary_text = self._format_summary_message(summary)
            summary_msg = BaseMessage(
                role_name="System",
                role_type=RoleType.ASSISTANT,
                meta_dict={},
                content=summary_text,
            )
            summary_record = MemoryRecord(
                message=summary_msg,
                role_at_backend=OpenAIBackendRole.SYSTEM,
                agent_id="",
            )
            new_history.write_record(summary_record)

            # 2. （ MemoryRecord）
            for record in recent_messages:
                new_history.write_record(record)

            old_count = len(messages)
            new_count = len(recent_messages) + 1  # +1

            self.logger.info(
                f"✅ History compressed: {old_count} messages → {new_count} messages "
                f"({old_count - new_count} saved)"
            )

            return new_history

        except Exception as e:
            self.logger.error(f"❌ Failed to compress history: {e}")
            import traceback

            traceback.print_exc()
            return chat_history  #

    def _create_summary_prompt(self, history_text: str) -> str:
        """


        Args:
            history_text:

        Returns:

        """
        prompt = f"""
Analyze the following conversation history and extract key reusable information.

**Conversation History:**
{history_text[:5000]}  # ， token

**Task:**
Extract and summarize:
1. **User Goals**: What the user is trying to achieve
2. **Completed Tasks**: Tasks that have been successfully completed
3. **Tools Used**: Which tools were used and why (format: {{"tool_name": "reason"}})
4. **Discoveries**: Key insights, findings, or learnings
5. **Successful Approaches**: Technical solutions or strategies that worked well
6. **Key Decisions**: Important decision points that shaped the direction

**Output Format:**
Return a JSON object with the following structure:
{{
  "user_goals": ["goal1", "goal2", ...],
  "completed_tasks": ["task1", "task2", ...],
  "tools_used": {{"tool1": "reason1", "tool2": "reason2"}},
  "discoveries": ["discovery1", "discovery2", ...],
  "successful_approaches": ["approach1", "approach2", ...],
  "key_decisions": ["decision1", "decision2", ...]
}}

**Important:**
- Be concise but comprehensive
- Focus on actionable and reusable information
- Omit redundant or trivial details
"""
        return prompt

    def _format_summary_message(self, summary: ContextSummary) -> str:
        """


        Args:
            summary:

        Returns:

        """
        message = "=== Previous Conversation Summary ===\n\n"
        message += summary.to_text()
        message += "\n\n=== End of Summary ===\n"
        message += "(The following messages are recent interactions)"

        return message

    def get_all_summaries(self) -> List[ContextSummary]:
        """"""
        return self.previous_summaries.copy()

    def clear_summaries(self):
        """"""
        self.previous_summaries = []
        self.logger.info("🗑️  All summaries cleared")

    def get_stats(self) -> Dict[str, Any]:
        """"""
        total_tasks = sum(len(s.completed_tasks) for s in self.previous_summaries)
        total_tools = sum(len(s.tools_used) for s in self.previous_summaries)
        total_discoveries = sum(len(s.discoveries) for s in self.previous_summaries)

        return {
            "total_summaries": len(self.previous_summaries),
            "total_tasks_extracted": total_tasks,
            "total_tools_tracked": total_tools,
            "total_discoveries": total_discoveries,
            "summary_threshold": self.threshold,
            "recent_messages_kept": self.recent_keep,
        }

    def __repr__(self):
        return (
            f"ProgressiveContextSummarizer("
            f"threshold={self.threshold}, "
            f"summaries={len(self.previous_summaries)})"
        )
