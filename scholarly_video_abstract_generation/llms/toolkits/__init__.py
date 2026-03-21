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
Paper2Video 工具包集合
基于 CAMEL 框架实现，支持自定义工具包和 CAMEL 原生工具包
"""

from typing import Dict, Type, Any

# 导入自定义工具包
from .video_generation import VideoGenerationToolkit
from .audio_generation import AudioGenerationToolkit
from .image_generation import ImageGenerationToolkit
from .math_visualization import MathVisualizationToolkit
from .video_evaluation import VideoEvaluationToolkit

# 导入 CAMEL 原生工具包
try:
    from camel.toolkits import (
        BrowserToolkit,
        CodeExecution,
        ContextSummarizerToolkit,
    )

    has_camel_toolkits = True
except ImportError:
    has_camel_toolkits = False

# 工具包映射表
TOOLKIT_MAPPING: Dict[str, Type] = {
    # 自定义工具包
    "video_generation": VideoGenerationToolkit,
    "audio_generation": AudioGenerationToolkit,
    "image_generation": ImageGenerationToolkit,
    "math_visualization": MathVisualizationToolkit,
    "video_evaluation": VideoEvaluationToolkit,
}

# 如果导入成功，添加 CAMEL 原生工具包
if has_camel_toolkits:
    TOOLKIT_MAPPING.update(
        {
            # CAMEL 原生工具包
            "browser": BrowserToolkit,
            "code_execution": CodeExecution,
            "context_summarizer": ContextSummarizerToolkit,
        }
    )


def create_toolkit(toolkit_name: str, **kwargs) -> Any:
    """
    工具包工厂函数，根据名称创建工具包实例

    Args:
        toolkit_name: 工具包名称
        **kwargs: 工具包初始化参数

    Returns:
        工具包实例

    Raises:
        ValueError: 如果工具包名称不存在
    """
    toolkit_class = TOOLKIT_MAPPING.get(toolkit_name)
    if not toolkit_class:
        raise ValueError(f"Unknown toolkit: {toolkit_name}")

    return toolkit_class(**kwargs)


def get_available_toolkits() -> list:
    """
    获取所有可用的工具包名称

    Returns:
        工具包名称列表
    """
    return list(TOOLKIT_MAPPING.keys())


__all__ = [
    # 自定义工具包
    "VideoGenerationToolkit",
    "AudioGenerationToolkit",
    "ImageGenerationToolkit",
    "MathVisualizationToolkit",
    "VideoEvaluationToolkit",
    # 工具包管理
    "create_toolkit",
    "get_available_toolkits",
    "TOOLKIT_MAPPING",
]

# 如果导入成功，添加 CAMEL 原生工具包到 __all__
if has_camel_toolkits:
    __all__.extend(
        [
            "BrowserToolkit",
            "CodeExecution",
            "ContextSummarizerToolkit",
        ]
    )
