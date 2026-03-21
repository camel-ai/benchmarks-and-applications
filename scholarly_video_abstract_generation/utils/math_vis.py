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
# ruff: noqa: F403, F405
from manim import *
from pathlib import Path
import textwrap
import subprocess
import sys
import json
import shutil


class Math_visual(Scene):
    """
    Manim Scene 类，用于生成数学可视化视频。

    该类会在右侧显示文本内容，左侧/底部显示由 LLM 生成的数学动画。
    animate 方法会被 replace_animate 函数动态替换为 LLM 生成的代码。
    """

    def __init__(self, plan=None):
        super().__init__()
        # 如果 plan 为 None，尝试从临时文件加载
        if plan is None:
            plan = self._load_plan_from_temp_file()
        self.plan = plan if plan else {}

    def _load_plan_from_temp_file(self):
        """从临时文件加载 plan 数据（用于 Manim 命令行调用）"""
        try:
            # 尝试从当前工作目录的临时文件加载
            temp_file = Path(".temp_plan.json")
            if temp_file.exists():
                with open(temp_file, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
        return None

    def construct(self):
        """
        构建场景：显示标题和文本内容，然后调用 animate 方法显示动画。
        """
        # 显示场景标题（如果存在）
        # if "scenario" in self.plan and self.plan["scenario"]:
        #     title = Text(
        #         self.plan["scenario"],
        #         font_size=36,
        #         color=WHITE
        #     ).to_edge(UP, buff=0.5)
        #     self.play(FadeIn(title), run_time=0.8)
        #     self.wait(0.2)

        # 准备文本内容区域（右侧）
        # 文本区域占据右侧 1/3 的宽度
        text_col_width = config.frame_width / 3
        text_col_center = RIGHT * (config.frame_width / 3)
        # 可用高度（留出上下边距）
        available_height = config.frame_height - 1.0  # 上下各留0.5的边距

        # 获取音频内容（将作为文本显示）
        audio_content = self.plan.get("audio_content", "")
        if not audio_content:
            audio_content = "No content available."

        # 根据文本长度智能调整换行宽度
        # 大幅增加每行字符数,减少总行数,从而可以使用更大字体
        if len(audio_content) > 600:
            wrap_width = 60  # 超长文本
        elif len(audio_content) > 400:
            wrap_width = 65  # 长文本
        elif len(audio_content) > 200:
            wrap_width = 70  # 中等文本
        else:
            wrap_width = 75  # 短文本

        wrapped_lines = textwrap.fill(audio_content, width=wrap_width).splitlines()

        # 动态计算合适的字体大小（同时考虑宽度和高度）
        optimal_font, line_spacing = self._calculate_optimal_font_size(
            wrapped_lines, text_col_width, available_height
        )

        # 创建段落文本
        paragraph = Paragraph(
            *wrapped_lines,
            font_size=optimal_font,
            line_spacing=line_spacing,
            alignment="left",  # 左对齐更易读
            color=WHITE,
        )
        # 将文本居中放置在右侧区域
        paragraph.move_to(text_col_center)

        # 显示文本内容
        self.play(FadeIn(paragraph), run_time=1.0)
        self.wait(0.5)

        # 调用 animate 方法（这个方法会被 LLM 生成的代码替换）
        try:
            self.animate()
        except Exception as e:
            # 如果 animate 方法执行失败，显示错误信息（用于调试）
            error_text = Text(
                f"Animation error: {str(e)[:50]}", font_size=20, color=RED
            ).to_corner(DL, buff=0.5)
            self.play(Write(error_text), run_time=1.0)
            self.wait(1.0)

    def _calculate_optimal_font_size(self, lines, max_width, max_height):
        """
        计算适合的字体大小，使文本能够适应指定宽度和高度。

        Args:
            lines: 文本行列表
            max_width: 最大宽度
            max_height: 最大高度

        Returns:
            (font_size, line_spacing): 合适的字体大小和行间距
        """
        if not lines:
            return 24, 1.2

        num_lines = len(lines)
        longest_line = max(lines, key=len)

        # 根据行数调整行间距
        if num_lines > 30:
            line_spacing = 0.8
        elif num_lines > 20:
            line_spacing = 0.9
        elif num_lines > 15:
            line_spacing = 1.0
        else:
            line_spacing = 1.2

        # 从大到小测试字体大小,优先使用更大的字体
        for font_size in range(60, 18, -1):  # 从60降到18,让字体更大
            # 测试宽度 (减小边距留出更多空间)
            test_text = Text(longest_line, font_size=font_size)
            if test_text.width > max_width - 0.2:  # 从0.5减小到0.2
                continue

            # 估算总高度：字体大小 * 行数 * 行间距系数
            # Manim中，行高约等于 font_size * 0.04 * line_spacing
            estimated_height = font_size * 0.04 * num_lines * line_spacing

            if estimated_height <= max_height:
                return font_size, line_spacing

        # 如果还是太大，使用最小字体和最紧凑的行间距
        return 18, 0.65  # 最小字体设为18

    def animate(self):
        # Define a central point for the animation in the left 2/3 of the screen
        main_animation_center = LEFT * 2.5 + DOWN * 0.5

        # Abstract irregular domain (a complex polygon to suggest irregularity)
        # Points are relative to the origin, then scaled and moved to main_animation_center
        points = [
            [-2, 1, 0],
            [-1, 2, 0],
            [1, 1.5, 0],
            [2, 0.5, 0],
            [1.5, -1, 0],
            [0, -2, 0],
            [-1.5, -1.5, 0],
            [-2.5, 0, 0],
        ]
        irregular_domain = Polygon(
            *points, color=BLUE_E, fill_opacity=0.6, stroke_width=2
        )
        irregular_domain.scale(0.6)  # Scale down to fit better
        irregular_domain.move_to(main_animation_center)

        self.play(Create(irregular_domain))
        self.wait(0.5)

        # Dynamic flow patterns (represented by a few dots moving)
        flow_dot1 = Dot(radius=0.05, color=RED).move_to(
            irregular_domain.get_center() + LEFT * 0.5 + UP * 0.3
        )
        flow_dot2 = Dot(radius=0.05, color=YELLOW).move_to(
            irregular_domain.get_center() + RIGHT * 0.4 + UP * 0.4
        )

        # Define simple end points for flow dots
        path1_end = irregular_domain.get_center() + RIGHT * 0.5 + DOWN * 0.3
        path2_end = irregular_domain.get_center() + LEFT * 0.4 + DOWN * 0.4

        self.play(FadeIn(flow_dot1), FadeIn(flow_dot2), run_time=0.5)
        self.play(
            flow_dot1.animate.move_to(path1_end),
            flow_dot2.animate.move_to(path2_end),
            run_time=2,
        )
        self.wait(0.5)

        # Equations subtly overlaid
        equation_text = (
            MathTex(
                r"\phi \frac{{\partial S_w}}{{\partial t}} + \nabla \cdot (K_w \nabla P_w) = 0",
                font_size=24,
                color=WHITE,  # Reduced font size to ensure it fits
            )
            .next_to(irregular_domain, UP, buff=0.5)
            .set_opacity(0.7)
        )  # Position relative to domain

        self.play(FadeIn(equation_text))
        self.wait(1)


def render_video(scene_dir, plan, output_filename="video.mp4"):
    """
    使用 Manim 渲染 Math_visual 场景到视频文件。

    Args:
        scene_dir: 场景输出目录（Path 对象或字符串）
        plan: 包含场景信息的字典，包含 'scenario' 和 'audio_content' 等字段
        output_filename: 输出视频文件名（默认为 "video.mp4"）

    Returns:
        生成的视频文件路径（Path 对象）

    Raises:
        Exception: 如果 Manim 渲染失败
    """
    import tempfile

    scene_dir = Path(scene_dir)
    scene_dir.mkdir(parents=True, exist_ok=True)
    output_path = scene_dir / output_filename

    # 获取当前文件的路径
    current_file = Path(__file__).resolve()

    # 使用系统临时目录来避免路径过长问题
    temp_dir = Path(tempfile.gettempdir()) / "manim_render"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # 将 plan 保存到临时文件
    temp_plan_file = temp_dir / ".temp_plan.json"
    try:
        with open(temp_plan_file, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False, indent=2)

        # 构建 Manim 命令
        # 使用低质量预设以提高渲染速度
        quality_flag = "-ql"  # low quality, 可选: -ql, -qm, -qh, -qp

        manim_cmd = [
            sys.executable,
            "-m",
            "manim",
            quality_flag,
            str(current_file),
            "Math_visual",
            "-o",
            str(output_path.stem),
        ]

        # 在临时目录执行命令（避免长路径问题）
        cwd = str(temp_dir)

        # 创建临时 plan 文件在工作目录（Manim 执行时的当前目录）
        work_temp_file = temp_dir / ".temp_plan.json"
        with open(work_temp_file, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False, indent=2)

        try:
            # 执行 Manim 渲染命令
            result = subprocess.run(
                manim_cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
                timeout=600,  # 10分钟超时
            )

            # Manim 默认输出到 media/videos/<file>/<quality>/<SceneClass>.mp4
            # 查找输出文件
            quality_map = {
                "-ql": "480p15",
                "-qm": "720p30",
                "-qh": "1080p60",
                "-qp": "2160p60",
            }
            quality_dir = quality_map.get(quality_flag, "480p15")

            media_dir = Path(cwd) / "media" / "videos" / current_file.stem / quality_dir
            manim_output = None

            if media_dir.exists():
                # 查找生成的 mp4 文件
                mp4_files = list(media_dir.glob("*.mp4"))
                if mp4_files:
                    # 使用最新的文件（如果有多个）
                    manim_output = max(mp4_files, key=lambda p: p.stat().st_mtime)

            # 如果找不到，尝试其他可能的位置
            if manim_output is None:
                possible_paths = [
                    scene_dir / f"{output_path.stem}.mp4",
                    media_dir / "Math_visual.mp4",
                ]
                for path in possible_paths:
                    if path.exists():
                        manim_output = path
                        break

            if manim_output and manim_output.exists():
                # 复制到目标位置
                if manim_output != output_path:
                    shutil.copy2(manim_output, output_path)
                return output_path
            else:
                # 检查是否有错误输出
                error_msg = result.stderr if result.stderr else "Unknown error"
                raise Exception(f"Manim output file not found. stderr: {error_msg}")

        except subprocess.TimeoutExpired:
            raise Exception("Manim rendering timed out after 10 minutes")
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr if e.stderr else str(e)
            raise Exception(f"Manim rendering failed: {error_msg}") from e
        except Exception as e:
            raise Exception(f"Failed to render video: {str(e)}") from e
        finally:
            # 清理临时文件
            for temp_file in [temp_plan_file, work_temp_file]:
                if temp_file.exists():
                    try:
                        temp_file.unlink()
                    except Exception:
                        pass
    except Exception:
        # 确保临时文件被清理
        if temp_plan_file.exists():
            try:
                temp_plan_file.unlink()
            except Exception:
                pass
        raise
