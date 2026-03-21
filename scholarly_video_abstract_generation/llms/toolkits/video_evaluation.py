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
视频评估工具包
包装现有的视频评估逻辑
直接继承 CAMEL BaseToolkit (移除自定义中间层)
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
from PIL import Image

from camel.toolkits import BaseToolkit, FunctionTool
from utils.videowork import extract_key_frames, image_to_images


class VideoEvaluationToolkit(BaseToolkit):
    """
    视频评估工具包
    基于关键帧提取和多模态模型评估视频质量

    完全遵循 CAMEL BaseToolkit 标准接口:
    - 直接继承 BaseToolkit (无中间层)
    - 实现 get_tools() 返回 FunctionTool 列表
    - 所有工具方法包含完整的文档字符串
    - 使用 CAMEL Agent 进行视觉评估
    """

    def __init__(
        self,
        evaluator_agent,
        timeout: Optional[float] = None,
    ):
        """
        初始化视频评估工具包

        Args:
            evaluator_agent: 评估用的 Agent（Paper2VideoAgent 实例）
            timeout: 工具包超时时间（秒）
        """
        super().__init__()
        self.evaluator_agent = evaluator_agent
        self.timeout = timeout

    def evaluate_video(
        self, video_path: str, plan: Dict[str, Any], evaluation_prompt: str
    ) -> Dict[str, Any]:
        """
        评估视频质量

        从视频中提取关键帧，使用多模态模型评估视频是否符合预期。
        主要用于判断生成的视频是否满足场景规划的要求。

        Args:
            video_path: 视频文件路径（本地路径）
            plan: 场景规划字典，应包含：
                 - scenario: 场景描述
                 - prompt: 生成提示词
                 - style: 场景风格
                 - audio_content: 音频内容
            evaluation_prompt: 评估提示词，描述评估的具体要求。
                             例如："评估这个视频是否准确展现了神经网络的前向传播过程"

        Returns:
            dict: 评估结果，包含：
                - success: 是否成功（bool）
                - feedback: 反馈内容（str）
                - scores: 各维度分数（dict，可选）
                - suggestions: 改进建议（list，可选）

        Raises:
            RuntimeError: 如果视频文件不存在或评估失败

        Note:
            - 会提取3个关键帧（1/4、1/2、3/4位置）
            - 评估基于视觉内容，不包含音频分析
            - 评估结果可能因模型而异
        """
        video_path_obj = Path(video_path)

        # 检查视频文件是否存在
        if not video_path_obj.exists():
            raise RuntimeError(f"Video file not found: {video_path}")

        try:
            # 1. 提取关键帧
            key_frames = extract_key_frames(video_path)

            if not key_frames:
                raise RuntimeError("Failed to extract key frames from video")

            # 2. 构建评估提示
            full_prompt = self._build_evaluation_prompt(
                plan=plan, evaluation_prompt=evaluation_prompt
            )

            # 3. 调用评估 Agent（多模态）
            eval_result_text = self.evaluator_agent(
                prompt=full_prompt,
                img_path=key_frames,  # 传递关键帧列表
            )

            # 4. 解析评估结果
            result = self._parse_evaluation_result(eval_result_text)

            return result

        except Exception as e:
            raise RuntimeError(f"Video evaluation failed: {e}")

    def evaluate_image_sequence(
        self, image_path: str, plan: Dict[str, Any], evaluation_prompt: str
    ) -> Dict[str, Any]:
        """
        评估图像序列（用于静态图像场景）

        与 evaluate_video 类似，但用于评估静态图像或图像序列。
        主要用于 captioning 和 slides 风格的场景。

        Args:
            image_path: 图像文件路径或图像序列路径
            plan: 场景规划字典
            evaluation_prompt: 评估提示词

        Returns:
            dict: 评估结果（格式同 evaluate_video）

        Raises:
            RuntimeError: 如果图像文件不存在或评估失败
        """
        image_path_obj = Path(image_path)

        # 检查图像文件是否存在
        if not image_path_obj.exists():
            raise RuntimeError(f"Image file not found: {image_path}")

        try:
            # 1. 将图像转换为列表（如果是单张图片）
            if image_path_obj.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                img_list = [Image.open(image_path)]
            else:
                # 如果是图像序列或其他格式
                img_list = image_to_images(image_path)

            if not img_list:
                raise RuntimeError("Failed to load images")

            # 2. 构建评估提示
            full_prompt = self._build_evaluation_prompt(
                plan=plan, evaluation_prompt=evaluation_prompt
            )

            # 3. 调用评估 Agent
            eval_result_text = self.evaluator_agent(
                prompt=full_prompt, img_path=img_list
            )

            # 4. 解析评估结果
            result = self._parse_evaluation_result(eval_result_text)

            return result

        except Exception as e:
            raise RuntimeError(f"Image evaluation failed: {e}")

    def _build_evaluation_prompt(
        self, plan: Dict[str, Any], evaluation_prompt: str
    ) -> str:
        """
        构建增强的评估提示词

        Args:
            plan: 场景规划
            evaluation_prompt: 基础评估提示

        Returns:
            str: 完整的评估提示词
        """
        # 增强提示词，包含更多上下文信息
        enhanced_prompt = f"""# 评估任务

请评估以下视觉内容是否符合预期要求。

## 预期内容
- **场景描述**: {plan.get("scenario", "N/A")}
- **生成提示词**: {plan.get("prompt", "N/A")}
- **场景风格**: {plan.get("style", "N/A")}
- **音频内容**: {plan.get("audio_content", "N/A")[:200]}...

## 评估要求
{evaluation_prompt}

## 输出格式
请按以下格式返回评估结果：
{{
    "SUCCESS": true/false,
    "FEEDBACK": "详细的反馈说明",
    "SUGGESTED_ACTION": "如果不成功，建议的改进措施（可选）"
}}

请仔细观察图像中的内容，判断是否：
1. 准确性：内容是否符合场景描述和提示词
2. 完整性：是否包含了所有必要的视觉元素
3. 质量：视觉呈现是否清晰、专业
4. 一致性：与音频内容是否匹配
"""
        return enhanced_prompt

    def _parse_evaluation_result(self, eval_text: str) -> Dict[str, Any]:
        """
        解析评估结果文本

        Args:
            eval_text: Agent 返回的评估文本

        Returns:
            dict: 结构化的评估结果
        """
        import re
        import json

        # 尝试从文本中提取 JSON
        try:
            # 查找 JSON 代码块
            json_match = re.search(
                r"```(?:json)?\s*(\{.*?\})\s*```", eval_text, re.DOTALL
            )
            if json_match:
                result = json.loads(json_match.group(1))
            else:
                # 直接尝试解析整个文本
                result = json.loads(eval_text)

            # 标准化字段名（大写转小写）
            standardized = {
                "success": result.get("SUCCESS", result.get("success", False)),
                "feedback": result.get("FEEDBACK", result.get("feedback", "")),
                "suggested_action": result.get(
                    "SUGGESTED_ACTION", result.get("suggested_action", None)
                ),
            }
            return standardized

        except (json.JSONDecodeError, AttributeError):
            # 如果无法解析 JSON，使用启发式方法
            success = any(
                keyword in eval_text.lower()
                for keyword in ["成功", "符合", "满足", "success", "true", "正确"]
            )

            return {"success": success, "feedback": eval_text, "suggested_action": None}

    def get_tools(self) -> List[FunctionTool]:
        """
        返回工具包中的所有工具

        这是 CAMEL BaseToolkit 的标准接口方法。
        将工具方法包装为 FunctionTool 对象，供 Agent 调用。

        Returns:
            List[FunctionTool]: CAMEL 原生 FunctionTool 对象列表
        """
        return [
            FunctionTool(self.evaluate_video),
            FunctionTool(self.evaluate_image_sequence),
        ]
