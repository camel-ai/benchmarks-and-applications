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
import subprocess
import os
import tempfile
from pathlib import Path

# PyMOL is optional - only needed for molecular visualization
try:
    from pymol import cmd

    PYMOL_AVAILABLE = True
except ImportError:
    PYMOL_AVAILABLE = False
    cmd = None


def generate_mol_animation(pdb_file: str, output_mp4: str) -> None:
    if not PYMOL_AVAILABLE:
        print("⚠️  Warning: PyMOL is not installed. Skipping molecular visualization.")
        print("   To enable this feature, install PyMOL separately.")
        return

    # 尝试使用项目目录下的 ffmpeg
    project_root = Path(__file__).parent.parent
    local_ffmpeg = project_root / "ffmpeg" / "bin" / "ffmpeg.exe"

    if local_ffmpeg.exists():
        ffmpeg_cmd = str(local_ffmpeg)
    else:
        ffmpeg_cmd = "ffmpeg"  # 使用系统 PATH 中的 ffmpeg
    cmd.reinitialize()
    cmd.load(pdb_file)
    cmd.bg_color("white")
    cmd.color("marine", "all")

    # choosable
    cmd.hide("everything")  #
    cmd.show("sticks")  #
    cmd.show("spheres", "elem C")  # choosable
    # finish

    cmd.zoom("all", 2)
    frames = 60
    cmd.mset(f"1-{frames}")
    temp_dir = tempfile.mkdtemp(prefix="pymol_")

    for i in range(1, frames + 1):
        cmd.frame(i)
        angle = (i - 1) * 180 / frames
        cmd.turn("y", angle)
        cmd.png(
            os.path.join(temp_dir, f"frame{i:04d}.png"),
            width=1280,
            height=720,
            dpi=150,
            ray=0,
        )
    cmd.reinitialize()
    try:
        # 检查 ffmpeg 是否可用
        subprocess.run(
            [ffmpeg_cmd, "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        # 合成视频
        subprocess.run(
            [
                ffmpeg_cmd,
                "-y",
                "-framerate",
                "12",
                "-i",
                os.path.join(temp_dir, "frame%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                output_mp4,
            ],
            check=True,
        )
        print(f"Complete → {output_mp4}")
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise RuntimeError(
            f"ffmpeg not found or failed. Please install ffmpeg or place it in {project_root / 'ffmpeg' / 'bin'}"
        ) from e


# #
# generate_mol_animation(
#     r"C:\Users\Stan\Desktop\AgenticIR-main\dataset\9ngi.pdb",
#     r"C:\Users\Stan\Desktop\AgenticIR-main\dataset\1.mp4"

# )
