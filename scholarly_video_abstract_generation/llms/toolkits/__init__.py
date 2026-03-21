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
Paper2Video
 CAMEL ， CAMEL
"""

from typing import Dict, Type, Any

#
from .video_generation import VideoGenerationToolkit
from .audio_generation import AudioGenerationToolkit
from .image_generation import ImageGenerationToolkit
from .math_visualization import MathVisualizationToolkit
from .video_evaluation import VideoEvaluationToolkit

#  CAMEL
try:
    from camel.toolkits import (
        BrowserToolkit,
        CodeExecution,
        ContextSummarizerToolkit,
    )

    has_camel_toolkits = True
except ImportError:
    has_camel_toolkits = False

#
TOOLKIT_MAPPING: Dict[str, Type] = {
    #
    "video_generation": VideoGenerationToolkit,
    "audio_generation": AudioGenerationToolkit,
    "image_generation": ImageGenerationToolkit,
    "math_visualization": MathVisualizationToolkit,
    "video_evaluation": VideoEvaluationToolkit,
}

# ， CAMEL
if has_camel_toolkits:
    TOOLKIT_MAPPING.update(
        {
            # CAMEL
            "browser": BrowserToolkit,
            "code_execution": CodeExecution,
            "context_summarizer": ContextSummarizerToolkit,
        }
    )


def create_toolkit(toolkit_name: str, **kwargs) -> Any:
    """
    ，

    Args:
        toolkit_name:
        **kwargs:

    Returns:


    Raises:
        ValueError:
    """
    toolkit_class = TOOLKIT_MAPPING.get(toolkit_name)
    if not toolkit_class:
        raise ValueError(f"Unknown toolkit: {toolkit_name}")

    return toolkit_class(**kwargs)


def get_available_toolkits() -> list:
    """


    Returns:

    """
    return list(TOOLKIT_MAPPING.keys())


__all__ = [
    #
    "VideoGenerationToolkit",
    "AudioGenerationToolkit",
    "ImageGenerationToolkit",
    "MathVisualizationToolkit",
    "VideoEvaluationToolkit",
    #
    "create_toolkit",
    "get_available_toolkits",
    "TOOLKIT_MAPPING",
]

# ， CAMEL  __all__
if has_camel_toolkits:
    __all__.extend(
        [
            "BrowserToolkit",
            "CodeExecution",
            "ContextSummarizerToolkit",
        ]
    )
