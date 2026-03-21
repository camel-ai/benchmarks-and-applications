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


CAMEL BaseToolkit ()
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
from PIL import Image

from camel.toolkits import BaseToolkit, FunctionTool
from utils.videowork import extract_key_frames, image_to_images


class VideoEvaluationToolkit(BaseToolkit):
    """



     CAMEL BaseToolkit :
    -  BaseToolkit ()
    -  get_tools()  FunctionTool
    -
    -  CAMEL Agent
    """

    def __init__(
        self,
        evaluator_agent,
        timeout: Optional[float] = None,
    ):
        """


        Args:
            evaluator_agent:  Agent（Paper2VideoAgent ）
            timeout: （）
        """
        super().__init__()
        self.evaluator_agent = evaluator_agent
        self.timeout = timeout

    def evaluate_video(
        self, video_path: str, plan: Dict[str, Any], evaluation_prompt: str
    ) -> Dict[str, Any]:
        """


        ，。
        。

        Args:
            video_path: （）
            plan: ，：
                 - scenario:
                 - prompt:
                 - style:
                 - audio_content:
            evaluation_prompt: ，。
                             ：""

        Returns:
            dict: ，：
                - success: （bool）
                - feedback: （str）
                - scores: （dict，）
                - suggestions: （list，）

        Raises:
            RuntimeError:

        Note:
            - 3（1/4、1/2、3/4）
            - ，
            -
        """
        video_path_obj = Path(video_path)

        #
        if not video_path_obj.exists():
            raise RuntimeError(f"Video file not found: {video_path}")

        try:
            # 1.
            key_frames = extract_key_frames(video_path)

            if not key_frames:
                raise RuntimeError("Failed to extract key frames from video")

            # 2.
            full_prompt = self._build_evaluation_prompt(
                plan=plan, evaluation_prompt=evaluation_prompt
            )

            # 3.  Agent（）
            eval_result_text = self.evaluator_agent(
                prompt=full_prompt,
                img_path=key_frames,  #
            )

            # 4.
            result = self._parse_evaluation_result(eval_result_text)

            return result

        except Exception as e:
            raise RuntimeError(f"Video evaluation failed: {e}")

    def evaluate_image_sequence(
        self, image_path: str, plan: Dict[str, Any], evaluation_prompt: str
    ) -> Dict[str, Any]:
        """
        （）

         evaluate_video ，。
         captioning  slides 。

        Args:
            image_path:
            plan:
            evaluation_prompt:

        Returns:
            dict: （ evaluate_video）

        Raises:
            RuntimeError:
        """
        image_path_obj = Path(image_path)

        #
        if not image_path_obj.exists():
            raise RuntimeError(f"Image file not found: {image_path}")

        try:
            # 1. （）
            if image_path_obj.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                img_list = [Image.open(image_path)]
            else:
                #
                img_list = image_to_images(image_path)

            if not img_list:
                raise RuntimeError("Failed to load images")

            # 2.
            full_prompt = self._build_evaluation_prompt(
                plan=plan, evaluation_prompt=evaluation_prompt
            )

            # 3.  Agent
            eval_result_text = self.evaluator_agent(
                prompt=full_prompt, img_path=img_list
            )

            # 4.
            result = self._parse_evaluation_result(eval_result_text)

            return result

        except Exception as e:
            raise RuntimeError(f"Image evaluation failed: {e}")

    def _build_evaluation_prompt(
        self, plan: Dict[str, Any], evaluation_prompt: str
    ) -> str:
        """


        Args:
            plan:
            evaluation_prompt:

        Returns:
            str:
        """
        # ，
        enhanced_prompt = f"""#

。

##
- ****: {plan.get("scenario", "N/A")}
- ****: {plan.get("prompt", "N/A")}
- ****: {plan.get("style", "N/A")}
- ****: {plan.get("audio_content", "N/A")[:200]}...

##
{evaluation_prompt}

##
：
{{
    "SUCCESS": true/false,
    "FEEDBACK": "",
    "SUGGESTED_ACTION": "，（）"
}}

，：
1. ：
2. ：
3. ：、
4. ：
"""
        return enhanced_prompt

    def _parse_evaluation_result(self, eval_text: str) -> Dict[str, Any]:
        """


        Args:
            eval_text: Agent

        Returns:
            dict:
        """
        import re
        import json

        #  JSON
        try:
            #  JSON
            json_match = re.search(
                r"```(?:json)?\s*(\{.*?\})\s*```", eval_text, re.DOTALL
            )
            if json_match:
                result = json.loads(json_match.group(1))
            else:
                #
                result = json.loads(eval_text)

            # （）
            standardized = {
                "success": result.get("SUCCESS", result.get("success", False)),
                "feedback": result.get("FEEDBACK", result.get("feedback", "")),
                "suggested_action": result.get(
                    "SUGGESTED_ACTION", result.get("suggested_action", None)
                ),
            }
            return standardized

        except (json.JSONDecodeError, AttributeError):
            #  JSON，
            success = any(
                keyword in eval_text.lower()
                for keyword in ["", "", "", "success", "true", ""]
            )

            return {"success": success, "feedback": eval_text, "suggested_action": None}

    def get_tools(self) -> List[FunctionTool]:
        """


         CAMEL BaseToolkit 。
         FunctionTool ， Agent 。

        Returns:
            List[FunctionTool]: CAMEL  FunctionTool
        """
        return [
            FunctionTool(self.evaluate_video),
            FunctionTool(self.evaluate_image_sequence),
        ]
