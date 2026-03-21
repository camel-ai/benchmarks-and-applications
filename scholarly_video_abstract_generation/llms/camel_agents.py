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
CAMEL Agent 管理类
负责创建和管理 Paper2Video 中使用的各种 Agent
"""

from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import logging

from camel.agents import ChatAgent, CriticAgent
from camel.memories import ChatHistoryMemory, AgentMemory
from camel.messages import BaseMessage

from .config_loader import ConfigLoader


class Paper2VideoAgent:
    """
    Paper2Video 的 CAMEL Agent 包装类
    提供与原有接口兼容的调用方式
    """

    def __init__(
        self,
        model_name: str,
        config_path: Path,
        logger: Optional[logging.Logger] = None,
        system_message: Optional[str] = None,
        use_memory: bool = False,
        memory: Optional[AgentMemory] = None,
    ):
        """
        初始化 Agent

        Args:
            model_name: 模型名称，如 "GPT4_AZ", "GEMINI"
            config_path: 配置文件路径
            logger: Python logger 实例
            system_message: 系统消息
            use_memory: 是否启用记忆
            memory: 外部传入的记忆实例（用于共享记忆）
        """
        self.model_name = model_name
        self.logger = logger
        self.system_message = system_message

        # 加载配置
        self.config_loader = ConfigLoader(config_path)

        # 创建 CAMEL 模型
        self.model = self._create_model()

        # 创建或使用提供的记忆
        if memory is not None:
            self.memory = memory
        elif use_memory:
            # 创建记忆需要 context_creator
            from camel.memories import ScoreBasedContextCreator

            context_creator = ScoreBasedContextCreator(
                self.model.token_counter,
                self.model.token_limit,
            )
            self.memory = ChatHistoryMemory(
                context_creator=context_creator,
            )
        else:
            self.memory = None

        # 创建 ChatAgent with extended timeout and retry settings
        self.agent = ChatAgent(
            system_message=system_message,
            model=self.model,
            memory=self.memory,
            step_timeout=600.0,  # 增加到10分钟，防止网络慢时卡死
            tool_execution_timeout=600.0,  # 工具执行超时也增加到10分钟
            retry_attempts=5,  # 增加重试次数从3到5
            retry_delay=2.0,  # 重试延迟从1秒增加到2秒
        )

        # 日志记录
        if self.logger:
            self.logger.info(f"Created CAMEL Agent: {model_name}")
            if system_message:
                self.logger.info(f"System Message: {system_message[:200]}...")

    def _create_model(self):
        """创建 CAMEL 模型实例"""
        # 获取模型配置
        model_config = self.config_loader.get_model_config(self.model_name)

        # 使用 ModelFactory 创建模型
        try:
            # 所有第三方 API 都使用 OpenAICompatibleModel
            from camel.models import OpenAICompatibleModel

            model = OpenAICompatibleModel(
                model_type=model_config["model_type"],
                api_key=model_config["api_key"],
                url=model_config.get("url"),
                model_config_dict={
                    "temperature": model_config["temperature"],
                    "max_tokens": model_config["max_tokens"],
                },
            )

            if self.logger:
                self.logger.info(
                    f"Model created: OpenAI-Compatible - {model_config['model_type']}"
                )

            return model

        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to create model: {e}")
            raise

    def __call__(
        self,
        prompt: str = "",
        img_path: Optional[Union[Path, List[Path]]] = None,
        content_text: Optional[str] = None,
        content_source: Optional[Path] = None,  # 兼容旧接口
        response_format: Optional[Any] = None,
    ) -> str:
        """
        调用 Agent 生成响应（兼容原有接口）

        Args:
            prompt: 提示词
            img_path: 图片路径（单个或列表）
            content_text: 论文内容文本
            response_format: Pydantic 模型或 JSON schema

        Returns:
            生成的文本响应
        """
        # 构建完整 prompt
        full_prompt = self._build_prompt(prompt, content_text)

        # 处理图片
        if img_path is not None:
            message = self._create_multimodal_message(full_prompt, img_path)
        else:
            message = full_prompt

        # 调用 Agent with timeout protection and retry logic
        import time

        max_retries = 3
        retry_count = 0

        while retry_count < max_retries:
            try:
                if response_format:
                    # 使用结构化输出
                    try:
                        response = self.agent.step(
                            message, response_format=response_format
                        )
                        result = response.msgs[0].content
                        # ⏱️ Rate limit protection
                        time.sleep(65)
                    except (TypeError, Exception) as struct_error:
                        # 结构化输出失败，降级为文本解析
                        if self.logger:
                            self.logger.warning(
                                f"Structured output failed: {struct_error}, falling back to text parsing"
                            )
                        response = self.agent.step(message)
                        result = response.msgs[0].content
                        # ⏱️ Rate limit protection
                        time.sleep(65)
                else:
                    # 普通文本输出
                    response = self.agent.step(message)
                    result = response.msgs[0].content

                # ⏱️ Rate limit protection: Wait 13s after each API call to avoid 5RPM limit
                time.sleep(65)

                # 记录日志
                if self.logger:
                    self._log_interaction(full_prompt, img_path, result)

                return result

            except TimeoutError as e:
                retry_count += 1
                if self.logger:
                    self.logger.warning(
                        f"Request timeout (attempt {retry_count}/{max_retries}): {e}"
                    )
                if retry_count < max_retries:
                    wait_time = retry_count * 5  # 递增等待时间：5s, 10s, 15s
                    if self.logger:
                        self.logger.info(f"Retrying after {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    if self.logger:
                        self.logger.error("Max retries reached, request failed")
                    raise

            except Exception as e:
                if self.logger:
                    self.logger.error(f"Agent call failed: {e}")
                raise

    def _build_prompt(self, prompt: str, content_text: Optional[str] = None) -> str:
        """
        构建完整的 prompt

        Args:
            prompt: 用户提示词
            content_text: 论文内容文本

        Returns:
            完整的 prompt
        """
        if content_text:
            # 限制文本长度
            max_chars = 50000
            if len(content_text) > max_chars:
                content_text = content_text[:max_chars] + "\n\n[...文本已截断...]"

            return f"""# 文章内容

{content_text}

---

# 任务要求

{prompt}"""
        else:
            return prompt

    def _create_multimodal_message(
        self, prompt: str, img_paths: Union[Path, List[Path]]
    ) -> BaseMessage:
        """
        创建包含图片的多模态消息

        Args:
            prompt: 文本提示
            img_paths: 图片路径（单个或列表）

        Returns:
            BaseMessage 对象
        """
        from PIL import Image as PILImage
        import tempfile
        import os

        # 确保 img_paths 是列表
        if not isinstance(img_paths, list):
            img_paths = [img_paths]

        # 构建内容列表
        content = [{"type": "text", "text": prompt}]

        # 添加图片
        for img_item in img_paths:
            if isinstance(img_item, PILImage.Image):
                # PIL Image 对象 - 保存到临时文件
                temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                img_item.save(temp_file.name)
                img_path_str = temp_file.name
            elif isinstance(img_item, Path):
                img_path_str = str(img_item.resolve())
            elif isinstance(img_item, str):
                img_path_str = (
                    img_item
                    if os.path.isabs(img_item)
                    else str(Path(img_item).resolve())
                )
            else:
                # 尝试转为字符串
                img_path_str = str(img_item)

            content.append({"type": "image", "image": img_path_str})

        # 创建消息
        message = BaseMessage.make_user_message(role_name="user", content=content)

        return message

    def _log_interaction(
        self, prompt: str, img_paths: Optional[Union[Path, List[Path]]], response: str
    ):
        """
        使用 CAMEL 日志系统记录交互

        Args:
            prompt: 提示词
            img_paths: 图片路径
            response: 响应
        """
        self.logger.info("=" * 80)
        self.logger.info(f"Agent: {self.model_name}")
        self.logger.info("-" * 80)
        self.logger.info(f"Prompt:\n{prompt[:500]}...")

        if img_paths:
            img_list = img_paths if isinstance(img_paths, list) else [img_paths]
            self.logger.info(f"Images: {len(img_list)} image(s)")
            for i, img in enumerate(img_list):
                self.logger.info(f"  - Image {i + 1}: {img}")

        self.logger.info("-" * 80)
        self.logger.info(f"Response:\n{response[:500]}...")
        self.logger.info("=" * 80)

    def reset(self):
        """重置 Agent 记忆"""
        if self.memory:
            self.agent.reset()
            if self.logger:
                self.logger.info(f"Agent {self.model_name} memory reset")

    def add_to_memory(self, role: str, content: str):
        """
        向记忆中添加消息

        Args:
            role: 角色（system/user/assistant）
            content: 消息内容
        """
        if self.memory:
            message = BaseMessage(
                role_name=role, role_type=role, meta_dict={}, content=content
            )
            self.memory.write_records([message])


class AgentFactory:
    """Agent 工厂类，统一创建和管理所有 Agent"""

    def __init__(
        self,
        config_path: Path,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化 Agent 工厂

        Args:
            config_path: 配置文件路径
            logger: Logger 实例
        """
        self.config_path = config_path
        self.logger = logger

        # 初始化配置加载器
        self.config_loader = ConfigLoader(config_path)

        # 存储已创建的 agents
        self.agents: Dict[str, Paper2VideoAgent] = {}

    def create_agent(
        self,
        name: str,
        model_name: str,
        system_message: Optional[str] = None,
        use_memory: bool = False,
        shared_memory: Optional[AgentMemory] = None,
    ) -> Paper2VideoAgent:
        """
        创建普通 Chat Agent

        Args:
            name: Agent 名称（用于标识）
            model_name: 模型名称
            system_message: 系统消息
            use_memory: 是否启用记忆
            shared_memory: 共享记忆实例

        Returns:
            Paper2VideoAgent 实例
        """
        agent = Paper2VideoAgent(
            model_name=model_name,
            config_path=self.config_path,
            logger=self.logger,
            system_message=system_message,
            use_memory=use_memory,
            memory=shared_memory,
        )

        self.agents[name] = agent
        return agent

    def create_critic_agent(
        self,
        name: str,
        model_name: str,
        system_message: Optional[str] = None,
        use_memory: bool = False,
        shared_memory: Optional[AgentMemory] = None,
    ) -> Paper2VideoAgent:
        """
        创建 Critic Agent

        Args:
            name: Agent 名称（用于标识）
            model_name: 模型名称
            system_message: 系统消息
            use_memory: 是否启用记忆
            shared_memory: 共享记忆实例

        Returns:
            Paper2VideoAgent 实例，内部包含 CriticAgent
        """
        # 创建基础 Paper2VideoAgent
        agent = Paper2VideoAgent(
            model_name=model_name,
            config_path=self.config_path,
            logger=self.logger,
            system_message=system_message
            or "You are a professional video content evaluation expert, skilled at assessing video quality from multiple dimensions.",
            use_memory=use_memory,
            memory=shared_memory,
        )

        # 将内部 agent 替换为 CriticAgent
        agent.agent = CriticAgent(
            system_message=system_message
            or "You are a professional video content evaluation expert, skilled at assessing video quality from multiple dimensions.",
            model=agent.model,
            memory=agent.memory,
        )

        self.agents[name] = agent
        return agent

    def create_task_agent(
        self,
        name: str,
        model_name: str,
        system_message: Optional[str] = None,
        use_memory: bool = False,
        shared_memory: Optional[AgentMemory] = None,
    ) -> Paper2VideoAgent:
        """
        创建 Task Agent

        Args:
            name: Agent 名称（用于标识）
            model_name: 模型名称
            system_message: 系统消息
            use_memory: 是否启用记忆
            shared_memory: 共享记忆实例

        Returns:
            Paper2VideoAgent 实例，内部使用普通ChatAgent实现任务规划功能
        """
        # TaskPlannerAgent在当前CAMEL版本中参数不兼容，使用普通ChatAgent替代
        return self.create_agent(
            name=name,
            model_name=model_name,
            system_message=system_message
            or "You are a professional task planner, skilled at breaking down complex tasks into executable subtasks.",
            use_memory=use_memory,
            shared_memory=shared_memory,
        )

    def create_tool_selector_agent(
        self,
        name: str,
        model_name: str,
        system_message: Optional[str] = None,
        use_memory: bool = False,
        shared_memory: Optional[AgentMemory] = None,
    ) -> Paper2VideoAgent:
        """
        创建工具选择 Agent

        Args:
            name: Agent 名称（用于标识）
            model_name: 模型名称
            system_message: 系统消息
            use_memory: 是否启用记忆
            shared_memory: 共享记忆实例

        Returns:
            Paper2VideoAgent 实例，用于动态选择最佳工具
        """
        # 创建基础 Paper2VideoAgent
        agent = Paper2VideoAgent(
            model_name=model_name,
            config_path=self.config_path,
            logger=self.logger,
            system_message=system_message
            or "You are an intelligent tool selection expert, skilled at choosing the best tool combination based on task requirements. Please consider factors like tool capabilities, performance, cost, and latency to select the most appropriate toolchain for each task.",
            use_memory=use_memory,
            memory=shared_memory,
        )

        # 工具选择Agent使用普通ChatAgent即可，通过提示词实现工具选择逻辑
        self.agents[name] = agent
        return agent

    def get_agent(self, name: str) -> Optional[Paper2VideoAgent]:
        """获取已创建的 Agent"""
        return self.agents.get(name)

    def reset_all_agents(self):
        """重置所有 Agent 的记忆"""
        for agent in self.agents.values():
            agent.reset()
