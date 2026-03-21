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
Progressive Context Summarizer - 渐进式上下文总结

基于 CAMEL 技术报告实现
防止长对话时的智能退化，减少 Token 使用
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import logging

from camel.agents import ChatAgent
from camel.memories import ChatHistoryMemory


class ContextSummary(BaseModel):
    """
    上下文总结结构

    基于 CAMEL 技术报告提取的关键可复用信息：
    - User goals（用户目标）
    - Completed tasks（完成任务）
    - Tools used（使用工具及原因）
    - Discoveries（发现的关键信息）
    - Successful approaches（成功的技术方案）
    - Key decisions（重要决策点）
    """

    user_goals: List[str] = Field(
        default_factory=list, description="用户在对话中的目标"
    )
    completed_tasks: List[str] = Field(
        default_factory=list, description="已完成的任务列表"
    )
    tools_used: Dict[str, str] = Field(
        default_factory=dict, description="工具名称 -> 使用原因"
    )
    discoveries: List[str] = Field(
        default_factory=list, description="发现的关键信息或见解"
    )
    successful_approaches: List[str] = Field(
        default_factory=list, description="成功的技术方案或策略"
    )
    key_decisions: List[str] = Field(default_factory=list, description="重要的决策点")

    def to_text(self) -> str:
        """转换为文本格式（用于注入到上下文）"""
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
    渐进式上下文总结器

    核心功能:
    1. 监控对话长度，触发总结
    2. 提取关键可复用信息
    3. 压缩历史对话，释放 Token
    4. 保留最近对话的完整上下文

    使用场景:
    - Working Memory 超过阈值时自动总结
    - 防止长对话时上下文冗余
    - 提取成功策略供后续复用
    """

    def __init__(
        self,
        summarizer_agent: ChatAgent,
        summary_trigger_threshold: int = 20,
        recent_messages_to_keep: int = 5,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化上下文总结器

        Args:
            summarizer_agent: 用于总结的 Agent（可以是轻量级模型以节省成本）
            summary_trigger_threshold: 触发总结的消息数量阈值
            recent_messages_to_keep: 总结后保留的最近消息数量
            logger: 日志记录器
        """
        self.agent = summarizer_agent
        self.threshold = summary_trigger_threshold
        self.recent_keep = recent_messages_to_keep
        self.logger = logger or logging.getLogger(__name__)

        # 历史总结缓存
        self.previous_summaries: List[ContextSummary] = []

        self.logger.info(
            f"✅ ProgressiveContextSummarizer initialized "
            f"(threshold={self.threshold}, keep_recent={self.recent_keep})"
        )

    def should_summarize(self, chat_history: ChatHistoryMemory) -> bool:
        """
        判断是否需要总结

        Args:
            chat_history: 聊天历史

        Returns:
            是否应该触发总结
        """
        # 获取消息数量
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
        总结当前上下文

        Args:
            chat_history: 聊天历史

        Returns:
            上下文总结
        """
        try:
            # 获取对话历史文本
            context = chat_history.get_context()

            # 如果是列表，转换为文本
            if isinstance(context, list):
                history_text = "\n".join(
                    [
                        f"{getattr(msg, 'role_name', 'unknown')}: {getattr(msg.message, 'content', '') if hasattr(msg, 'message') else str(msg)}"
                        for msg in context
                    ]
                )
            else:
                history_text = str(context)

            # 构建总结提示
            prompt = self._create_summary_prompt(history_text)

            # 调用 Agent 总结（使用结构化输出）
            self.logger.info("📝 Generating context summary...")

            # 注意：这里假设 summarizer_agent 支持 response_format 参数
            # 如果不支持，需要手动解析 JSON
            try:
                response = self.agent.step(prompt)
                response_text = response.msg.content

                # 尝试解析为 ContextSummary
                import json

                summary_data = json.loads(response_text)
                summary = ContextSummary(**summary_data)

            except Exception as parse_error:
                self.logger.warning(
                    f"⚠️  Failed to parse structured output: {parse_error}"
                )
                # 降级：创建空总结
                summary = ContextSummary()

            self.logger.info(
                f"✅ Summary generated: {len(summary.completed_tasks)} tasks, "
                f"{len(summary.tools_used)} tools, {len(summary.discoveries)} discoveries"
            )

            # 缓存总结
            self.previous_summaries.append(summary)

            return summary

        except Exception as e:
            self.logger.error(f"❌ Failed to summarize context: {e}")
            import traceback

            traceback.print_exc()
            return ContextSummary()  # 返回空总结

    def compress_history(
        self, chat_history: ChatHistoryMemory, summary: ContextSummary
    ) -> ChatHistoryMemory:
        """
        用总结替换旧对话，释放 Token

        策略:
        1. 保留最近 N 轮对话（完整上下文）
        2. 将之前的对话压缩为总结
        3. 总结作为系统消息注入

        Args:
            chat_history: 原始聊天历史
            summary: 上下文总结

        Returns:
            压缩后的新聊天历史
        """
        try:
            # 获取原始消息
            messages = chat_history.get_context()

            if not isinstance(messages, list):
                self.logger.warning("⚠️  Cannot compress: messages is not a list")
                return chat_history

            # 保留最近的消息
            recent_messages = (
                messages[-self.recent_keep :]
                if len(messages) > self.recent_keep
                else messages
            )

            # 创建新的聊天历史（复用原有的 context_creator）
            # 必须有 context_creator，否则无法创建新的 ChatHistoryMemory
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

            # 1. 添加总结消息（作为系统上下文）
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

            # 2. 添加最近的消息（这些已经是 MemoryRecord）
            for record in recent_messages:
                new_history.write_record(record)

            old_count = len(messages)
            new_count = len(recent_messages) + 1  # +1 是总结消息

            self.logger.info(
                f"✅ History compressed: {old_count} messages → {new_count} messages "
                f"({old_count - new_count} saved)"
            )

            return new_history

        except Exception as e:
            self.logger.error(f"❌ Failed to compress history: {e}")
            import traceback

            traceback.print_exc()
            return chat_history  # 失败时返回原历史

    def _create_summary_prompt(self, history_text: str) -> str:
        """
        创建总结提示词

        Args:
            history_text: 对话历史文本

        Returns:
            总结提示词
        """
        prompt = f"""
Analyze the following conversation history and extract key reusable information.

**Conversation History:**
{history_text[:5000]}  # 限制长度，避免超出 token 限制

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
        格式化总结为系统消息

        Args:
            summary: 上下文总结

        Returns:
            格式化的消息文本
        """
        message = "=== Previous Conversation Summary ===\n\n"
        message += summary.to_text()
        message += "\n\n=== End of Summary ===\n"
        message += "(The following messages are recent interactions)"

        return message

    def get_all_summaries(self) -> List[ContextSummary]:
        """获取所有历史总结"""
        return self.previous_summaries.copy()

    def clear_summaries(self):
        """清空总结缓存"""
        self.previous_summaries = []
        self.logger.info("🗑️  All summaries cleared")

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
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
