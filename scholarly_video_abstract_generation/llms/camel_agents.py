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
CAMEL Agent
 Paper2Video  Agent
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
    Paper2Video  CAMEL Agent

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
         Agent

        Args:
            model_name: ， "GPT4_AZ", "GEMINI"
            config_path:
            logger: Python logger
            system_message:
            use_memory:
            memory: （）
        """
        self.model_name = model_name
        self.logger = logger
        self.system_message = system_message

        #
        self.config_loader = ConfigLoader(config_path)

        #  CAMEL
        self.model = self._create_model()

        #
        if memory is not None:
            self.memory = memory
        elif use_memory:
            #  context_creator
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

        #  ChatAgent with extended timeout and retry settings
        self.agent = ChatAgent(
            system_message=system_message,
            model=self.model,
            memory=self.memory,
            step_timeout=600.0,  # 10，
            tool_execution_timeout=600.0,  # 10
            retry_attempts=5,  # 35
            retry_delay=2.0,  # 12
        )

        #
        if self.logger:
            self.logger.info(f"Created CAMEL Agent: {model_name}")
            if system_message:
                self.logger.info(f"System Message: {system_message[:200]}...")

    def _create_model(self):
        """CAMEL"""
        #
        model_config = self.config_loader.get_model_config(self.model_name)

        #  ModelFactory
        try:
            #  API  OpenAICompatibleModel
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
        content_source: Optional[Path] = None,  #
        response_format: Optional[Any] = None,
    ) -> str:
        """
         Agent （）

        Args:
            prompt:
            img_path: （）
            content_text:
            response_format: Pydantic  JSON schema

        Returns:

        """
        #  prompt
        full_prompt = self._build_prompt(prompt, content_text)

        #
        if img_path is not None:
            message = self._create_multimodal_message(full_prompt, img_path)
        else:
            message = full_prompt

        #  Agent with timeout protection and retry logic
        import time

        max_retries = 3
        retry_count = 0

        while retry_count < max_retries:
            try:
                if response_format:
                    #
                    try:
                        response = self.agent.step(
                            message, response_format=response_format
                        )
                        result = response.msgs[0].content
                        # ⏱️ Rate limit protection
                        time.sleep(65)
                    except (TypeError, Exception) as struct_error:
                        # ，
                        if self.logger:
                            self.logger.warning(
                                f"Structured output failed: {struct_error}, falling back to text parsing"
                            )
                        response = self.agent.step(message)
                        result = response.msgs[0].content
                        # ⏱️ Rate limit protection
                        time.sleep(65)
                else:
                    #
                    response = self.agent.step(message)
                    result = response.msgs[0].content

                # ⏱️ Rate limit protection: Wait 13s after each API call to avoid 5RPM limit
                time.sleep(65)

                #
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
                    wait_time = retry_count * 5  # ：5s, 10s, 15s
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
         prompt

        Args:
            prompt:
            content_text:

        Returns:
             prompt
        """
        if content_text:
            #
            max_chars = 50000
            if len(content_text) > max_chars:
                content_text = content_text[:max_chars] + "\n\n[......]"

            return f"""#

{content_text}

---

#

{prompt}"""
        else:
            return prompt

    def _create_multimodal_message(
        self, prompt: str, img_paths: Union[Path, List[Path]]
    ) -> BaseMessage:
        """


        Args:
            prompt:
            img_paths: （）

        Returns:
            BaseMessage
        """
        from PIL import Image as PILImage
        import tempfile
        import os

        #  img_paths
        if not isinstance(img_paths, list):
            img_paths = [img_paths]

        #
        content = [{"type": "text", "text": prompt}]

        #
        for img_item in img_paths:
            if isinstance(img_item, PILImage.Image):
                # PIL Image  -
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
                #
                img_path_str = str(img_item)

            content.append({"type": "image", "image": img_path_str})

        #
        message = BaseMessage.make_user_message(role_name="user", content=content)

        return message

    def _log_interaction(
        self, prompt: str, img_paths: Optional[Union[Path, List[Path]]], response: str
    ):
        """
         CAMEL

        Args:
            prompt:
            img_paths:
            response:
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
        """Agent"""
        if self.memory:
            self.agent.reset()
            if self.logger:
                self.logger.info(f"Agent {self.model_name} memory reset")

    def add_to_memory(self, role: str, content: str):
        """


        Args:
            role: （system/user/assistant）
            content:
        """
        if self.memory:
            message = BaseMessage(
                role_name=role, role_type=role, meta_dict={}, content=content
            )
            self.memory.write_records([message])


class AgentFactory:
    """Agent ， Agent"""

    def __init__(
        self,
        config_path: Path,
        logger: Optional[logging.Logger] = None,
    ):
        """
         Agent

        Args:
            config_path:
            logger: Logger
        """
        self.config_path = config_path
        self.logger = logger

        #
        self.config_loader = ConfigLoader(config_path)

        #  agents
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
         Chat Agent

        Args:
            name: Agent （）
            model_name:
            system_message:
            use_memory:
            shared_memory:

        Returns:
            Paper2VideoAgent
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
         Critic Agent

        Args:
            name: Agent （）
            model_name:
            system_message:
            use_memory:
            shared_memory:

        Returns:
            Paper2VideoAgent ， CriticAgent
        """
        #  Paper2VideoAgent
        agent = Paper2VideoAgent(
            model_name=model_name,
            config_path=self.config_path,
            logger=self.logger,
            system_message=system_message
            or "You are a professional video content evaluation expert, skilled at assessing video quality from multiple dimensions.",
            use_memory=use_memory,
            memory=shared_memory,
        )

        #  agent  CriticAgent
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
         Task Agent

        Args:
            name: Agent （）
            model_name:
            system_message:
            use_memory:
            shared_memory:

        Returns:
            Paper2VideoAgent ，ChatAgent
        """
        # TaskPlannerAgentCAMEL，ChatAgent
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
         Agent

        Args:
            name: Agent （）
            model_name:
            system_message:
            use_memory:
            shared_memory:

        Returns:
            Paper2VideoAgent ，
        """
        #  Paper2VideoAgent
        agent = Paper2VideoAgent(
            model_name=model_name,
            config_path=self.config_path,
            logger=self.logger,
            system_message=system_message
            or "You are an intelligent tool selection expert, skilled at choosing the best tool combination based on task requirements. Please consider factors like tool capabilities, performance, cost, and latency to select the most appropriate toolchain for each task.",
            use_memory=use_memory,
            memory=shared_memory,
        )

        # AgentChatAgent，
        self.agents[name] = agent
        return agent

    def get_agent(self, name: str) -> Optional[Paper2VideoAgent]:
        """Agent"""
        return self.agents.get(name)

    def reset_all_agents(self):
        """Agent"""
        for agent in self.agents.values():
            agent.reset()
