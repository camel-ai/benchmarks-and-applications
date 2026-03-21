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
数学可视化工具包
包装 Manim 数学动画生成功能
直接继承 CAMEL BaseToolkit (移除自定义中间层)
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
import time
import json
import sys
import tempfile

# 导入 CAMEL 工具
from camel.toolkits import BaseToolkit, FunctionTool, CodeExecutionToolkit


class MathVisualizationToolkit(BaseToolkit):
    """
    数学可视化工具包
    基于 Manim 生成数学动画视频
    使用 CAMEL 的 CodeExecutionToolkit 执行 Manim 代码

    完全遵循 CAMEL BaseToolkit 标准接口:
    - 直接继承 BaseToolkit (无中间层)
    - 使用 CAMEL CodeExecutionToolkit 作为底层工具
    - 实现 get_tools() 返回 FunctionTool 列表
    - 所有工具方法包含完整的文档字符串
    """

    # 重试配置
    MAX_RETRIES = 2
    RETRY_DELAY = 5
    TIMEOUT = 600  # 10分钟超时

    def __init__(
        self,
        config_path: Path,
        timeout: Optional[float] = None,
    ):
        """
        初始化数学可视化工具包

        Args:
            config_path: 配置文件路径（config.yml）
            timeout: 工具包超时时间（秒）
        """
        super().__init__()

        self.config_path = config_path
        self.timeout = timeout or self.TIMEOUT

        # 初始化 CAMEL 的代码执行工具
        self.code_executor = CodeExecutionToolkit(
            sandbox="subprocess",  # 使用 subprocess 模式
            verbose=False,
            timeout=self.timeout,
        )

    def generate_manim_video(
        self, plan: Dict[str, Any], scene_dir: str, output_filename: str = "video.mp4"
    ) -> str:
        """
        使用 CAMEL CodeExecutionToolkit 执行 Manim 代码生成数学动画视频

        注意：代码必须已经通过 replace_animate() 写入到 math_vis.py 文件中。
        此函数使用 CAMEL 的沙箱环境执行 manim 命令。

        Args:
            plan: 场景规划字典，应包含以下字段：
                 - audio_content: 音频文本内容（会显示在视频右侧）
                 - scenario: 场景描述
                 - prompt: 生成提示词
                 - time_cost: 预计时长
            scene_dir: 场景输出目录路径
            output_filename: 输出视频文件名（默认 "video.mp4"）

        Returns:
            str: 生成的视频文件路径（本地路径）

        Raises:
            RuntimeError: 如果视频生成失败

        Note:
            - 使用 CAMEL 的 CodeExecutionToolkit 提供超时控制和错误处理
            - 执行前需先调用 replace_animate() 将代码写入文件
            - 执行时间取决于动画复杂度，通常30秒-3分钟
            - 生成的视频为 MP4 格式，480p（低质量以提高速度）
            - 视频右侧会自动添加文本内容显示
        """
        retry_count = 0
        last_error = None

        while retry_count < self.MAX_RETRIES:
            try:
                scene_dir = Path(scene_dir)
                scene_dir.mkdir(parents=True, exist_ok=True)
                output_path = scene_dir / output_filename

                # 获取 math_vis.py 文件路径
                from utils import math_vis

                math_vis_file = Path(math_vis.__file__).resolve()

                # 使用系统临时目录
                temp_dir = Path(tempfile.gettempdir()) / "manim_render"
                temp_dir.mkdir(parents=True, exist_ok=True)

                # 将 plan 保存到临时文件（Manim Scene 会读取）
                temp_plan_file = temp_dir / ".temp_plan.json"
                with open(temp_plan_file, "w", encoding="utf-8") as f:
                    json.dump(plan, f, ensure_ascii=False, indent=2)

                # 构建 Manim 命令
                quality_flag = "-ql"  # low quality (480p15)
                manim_cmd = (
                    f"cd {temp_dir} && "
                    f"{sys.executable} -m manim "
                    f"{quality_flag} "
                    f"{math_vis_file} "
                    f"Math_visual "
                    f"-o {output_path.stem}"
                )

                # 使用 CAMEL 的 CodeExecutionToolkit 执行命令
                print("Executing Manim command via CAMEL CodeExecutionToolkit...")
                result = self.code_executor.execute_command(manim_cmd)

                # 解析执行结果
                if "Error" in result or "failed" in result.lower():
                    raise RuntimeError(f"Manim execution failed: {result}")

                # 查找生成的视频文件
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
                    # 尝试在 temp_dir 直接查找
                    mp4_files = list(temp_dir.glob("*.mp4"))
                    if mp4_files:
                        manim_output = max(mp4_files, key=lambda p: p.stat().st_mtime)

                if manim_output and manim_output.exists():
                    # 复制到目标位置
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

                # 判断是否应该重试
                error_msg = str(e).lower()

                # 不可重试的错误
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

                # 可以重试
                if retry_count < self.MAX_RETRIES:
                    delay = self.RETRY_DELAY
                    print(
                        f"Manim rendering failed (attempt {retry_count}/{self.MAX_RETRIES}): {e}"
                    )
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)

        # 所有重试都失败
        raise RuntimeError(
            f"Manim rendering failed after {self.MAX_RETRIES} attempts: {last_error}"
        )

    def validate_manim_code(self, code: str) -> Dict[str, Any]:
        """
        验证 Manim 代码的基本格式

        检查代码是否包含必需的元素，如 animate 函数、基本语法等。
        这是一个辅助函数，可以在执行前快速检查代码质量。

        Args:
            code: 要验证的 Manim 代码

        Returns:
            dict: 验证结果，包含：
                - is_valid: 是否有效（bool）
                - errors: 错误列表（List[str]）
                - warnings: 警告列表（List[str]）

        Example:
            >>> result = toolkit.validate_manim_code(code)
            >>> if not result["is_valid"]:
            >>>     print(f"Code errors: {result['errors']}")
        """
        errors = []
        warnings = []

        # 检查是否包含 animate 函数
        if "def animate(self)" not in code:
            errors.append("Missing 'def animate(self):' function")

        # 检查是否包含 import（不应该有）
        if "import " in code and code.strip().startswith("import"):
            warnings.append("Code contains import statements (will be ignored)")

        # 检查基本语法
        try:
            compile(code, "<string>", "exec")
        except SyntaxError as e:
            errors.append(f"Syntax error: {e}")

        # 检查是否有 self.play
        if "self.play(" not in code:
            warnings.append("No animation calls (self.play) found")

        return {"is_valid": len(errors) == 0, "errors": errors, "warnings": warnings}

    def get_tools(self) -> List[FunctionTool]:
        """
        返回工具包中的所有工具

        这是 CAMEL BaseToolkit 的标准接口方法。
        将工具方法包装为 FunctionTool 对象，供 Agent 调用。

        Returns:
            List[FunctionTool]: CAMEL 原生 FunctionTool 对象列表
        """
        return [
            FunctionTool(self.generate_manim_video),
            FunctionTool(self.validate_manim_code),
        ]
