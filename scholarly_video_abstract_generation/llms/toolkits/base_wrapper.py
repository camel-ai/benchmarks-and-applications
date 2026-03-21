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
Paper2Video 工具包基础类
扩展 CAMEL BaseToolkit，添加工具能力描述和工具链支持
"""

from typing import List, Dict, Any, Optional
from camel.toolkits import BaseToolkit


class Paper2VideoBaseToolkit(BaseToolkit):
    """
    Paper2Video 工具包基础类
    扩展 CAMEL BaseToolkit，添加工具能力描述和工具链支持
    """

    # 工具能力描述，子类需要覆盖
    CAPABILITIES: Dict[str, Dict[str, Any]] = {
        "default": {
            "description": "默认工具能力",
            "supported_tasks": [],
            "performance": "medium",
            "cost": "medium",
        }
    }

    def __init__(self, timeout: Optional[float] = None):
        """
        初始化工具包

        Args:
            timeout: 工具包超时时间（秒）
        """
        super().__init__(timeout=timeout)

    def get_capabilities(self) -> Dict[str, Dict[str, Any]]:
        """
        获取工具包的能力描述

        Returns:
            Dict[str, Dict[str, Any]]: 工具能力描述字典
        """
        return self.CAPABILITIES

    def execute_tool_chain(self, tool_chain: List[Dict[str, Any]], inputs: Any) -> Any:
        """
        执行工具链

        Args:
            tool_chain: 工具链配置，每个元素包含 tool_name 和 params
            inputs: 初始输入数据

        Returns:
            Any: 工具链执行结果

        Raises:
            RuntimeError: 如果工具链执行失败
        """
        result = inputs

        for i, tool_step in enumerate(tool_chain):
            tool_name = tool_step.get("tool_name")
            params = tool_step.get("params", {})

            if not tool_name:
                raise RuntimeError(f"Tool name not specified in step {i}")

            # 检查工具是否存在
            if not hasattr(self, tool_name):
                raise RuntimeError(
                    f"Tool {tool_name} not found in {self.__class__.__name__}"
                )

            # 获取工具函数
            tool_func = getattr(self, tool_name)

            # 执行工具
            try:
                # 将上一步的结果作为输入
                if "inputs" in params:
                    params["inputs"] = result
                else:
                    # 如果工具不接受 inputs 参数，尝试将结果作为第一个参数
                    result = tool_func(result, **params)
                    continue

                result = tool_func(**params)
            except Exception as e:
                raise RuntimeError(
                    f"Tool chain execution failed at step {i} ({tool_name}): {e}"
                )

        return result

    def recommend_tool_chain(self, task_description: str) -> List[Dict[str, Any]]:
        """
        根据任务描述推荐工具链

        Args:
            task_description: 任务描述

        Returns:
            List[Dict[str, Any]]: 推荐的工具链配置
        """
        # 默认返回空工具链，子类可以覆盖此方法实现智能推荐
        return []
