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

Manim
CAMEL BaseToolkit ()
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
import time
import json
import sys
import tempfile

#  CAMEL
from camel.toolkits import BaseToolkit, FunctionTool, CodeExecutionToolkit


class MathVisualizationToolkit(BaseToolkit):
    """

     Manim
     CAMEL  CodeExecutionToolkit  Manim

     CAMEL BaseToolkit :
    -  BaseToolkit ()
    -  CAMEL CodeExecutionToolkit
    -  get_tools()  FunctionTool
    -
    """

    #
    MAX_RETRIES = 2
    RETRY_DELAY = 5
    TIMEOUT = 600  # 10

    def __init__(
        self,
        config_path: Path,
        timeout: Optional[float] = None,
    ):
        """


        Args:
            config_path: （config.yml）
            timeout: （）
        """
        super().__init__()

        self.config_path = config_path
        self.timeout = timeout or self.TIMEOUT

        #  CAMEL
        self.code_executor = CodeExecutionToolkit(
            sandbox="subprocess",  #  subprocess
            verbose=False,
            timeout=self.timeout,
        )

    def generate_manim_video(
        self, plan: Dict[str, Any], scene_dir: str, output_filename: str = "video.mp4"
    ) -> str:
        """
         CAMEL CodeExecutionToolkit  Manim

        ： replace_animate()  math_vis.py 。
         CAMEL  manim 。

        Args:
            plan: ，：
                 - audio_content: （）
                 - scenario:
                 - prompt:
                 - time_cost:
            scene_dir:
            output_filename: （ "video.mp4"）

        Returns:
            str: （）

        Raises:
            RuntimeError:

        Note:
            -  CAMEL  CodeExecutionToolkit
            -  replace_animate()
            - ，30-3
            -  MP4 ，480p（）
            -
        """
        retry_count = 0
        last_error = None

        while retry_count < self.MAX_RETRIES:
            try:
                scene_dir = Path(scene_dir)
                scene_dir.mkdir(parents=True, exist_ok=True)
                output_path = scene_dir / output_filename

                #  math_vis.py
                from utils import math_vis

                math_vis_file = Path(math_vis.__file__).resolve()

                #
                temp_dir = Path(tempfile.gettempdir()) / "manim_render"
                temp_dir.mkdir(parents=True, exist_ok=True)

                #  plan （Manim Scene ）
                temp_plan_file = temp_dir / ".temp_plan.json"
                with open(temp_plan_file, "w", encoding="utf-8") as f:
                    json.dump(plan, f, ensure_ascii=False, indent=2)

                #  Manim
                quality_flag = "-ql"  # low quality (480p15)
                manim_cmd = (
                    f"cd {temp_dir} && "
                    f"{sys.executable} -m manim "
                    f"{quality_flag} "
                    f"{math_vis_file} "
                    f"Math_visual "
                    f"-o {output_path.stem}"
                )

                #  CAMEL  CodeExecutionToolkit
                print("Executing Manim command via CAMEL CodeExecutionToolkit...")
                result = self.code_executor.execute_command(manim_cmd)

                #
                if "Error" in result or "failed" in result.lower():
                    raise RuntimeError(f"Manim execution failed: {result}")

                #
                quality_map = {
                    "-ql": "480p15",
                    "-qm": "720p30",
                    "-qh": "1080p60",
                    "-qp": "2160p60",
                }
                quality_dir = quality_map.get(quality_flag, "480p15")

                media_dir = (
                    temp_dir / "media" / "videos" / math_vis_file.stem / quality_dir
                )
                manim_output = None

                if media_dir.exists():
                    mp4_files = list(media_dir.glob("*.mp4"))
                    if mp4_files:
                        manim_output = max(mp4_files, key=lambda p: p.stat().st_mtime)

                if manim_output is None:
                    #  temp_dir
                    mp4_files = list(temp_dir.glob("*.mp4"))
                    if mp4_files:
                        manim_output = max(mp4_files, key=lambda p: p.stat().st_mtime)

                if manim_output and manim_output.exists():
                    #
                    import shutil

                    shutil.copy2(manim_output, output_path)
                    print(f"[OK] Manim video rendered: {output_path}")
                    return str(output_path)
                else:
                    raise RuntimeError(
                        f"Manim output not found. Expected in {media_dir}"
                    )

            except Exception as e:
                last_error = e
                retry_count += 1

                #
                error_msg = str(e).lower()

                #
                if any(
                    x in error_msg
                    for x in [
                        "syntaxerror",
                        "importerror",
                        "nameerror",
                        "indentationerror",
                    ]
                ):
                    raise RuntimeError(f"Non-retriable code error: {e}")

                #
                if retry_count < self.MAX_RETRIES:
                    delay = self.RETRY_DELAY
                    print(
                        f"Manim rendering failed (attempt {retry_count}/{self.MAX_RETRIES}): {e}"
                    )
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)

        #
        raise RuntimeError(
            f"Manim rendering failed after {self.MAX_RETRIES} attempts: {last_error}"
        )

    def validate_manim_code(self, code: str) -> Dict[str, Any]:
        """
         Manim

        ， animate 、。
        ，。

        Args:
            code:  Manim

        Returns:
            dict: ，：
                - is_valid: （bool）
                - errors: （List[str]）
                - warnings: （List[str]）

        Example:
            >>> result = toolkit.validate_manim_code(code)
            >>> if not result["is_valid"]:
            >>>     print(f"Code errors: {result['errors']}")
        """
        errors = []
        warnings = []

        #  animate
        if "def animate(self)" not in code:
            errors.append("Missing 'def animate(self):' function")

        #  import（）
        if "import " in code and code.strip().startswith("import"):
            warnings.append("Code contains import statements (will be ignored)")

        #
        try:
            compile(code, "<string>", "exec")
        except SyntaxError as e:
            errors.append(f"Syntax error: {e}")

        #  self.play
        if "self.play(" not in code:
            warnings.append("No animation calls (self.play) found")

        return {"is_valid": len(errors) == 0, "errors": errors, "warnings": warnings}

    def get_tools(self) -> List[FunctionTool]:
        """


         CAMEL BaseToolkit 。
         FunctionTool ， Agent 。

        Returns:
            List[FunctionTool]: CAMEL  FunctionTool
        """
        return [
            FunctionTool(self.generate_manim_video),
            FunctionTool(self.validate_manim_code),
        ]
