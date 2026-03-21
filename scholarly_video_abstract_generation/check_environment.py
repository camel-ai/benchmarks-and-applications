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
"""Environment checker for scholarly video abstract generation."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

REQUIRED_MODULES = [
    ("yaml", "PyYAML"),
    ("camel", "CAMEL-AI"),
    ("openai", "OpenAI"),
    ("google.generativeai", "Google Generative AI"),
    ("docling", "Docling"),
    ("cv2", "OpenCV"),
    ("PIL", "Pillow"),
    ("moviepy", "MoviePy"),
    ("numpy", "NumPy"),
    ("pandas", "Pandas"),
    ("chromadb", "ChromaDB"),
]

CRITICAL_PATHS = [
    Path("run_paper2video.py"),
    Path("pipeline/preacher.py"),
    Path("pipeline/prompts.py"),
    Path("llms/__init__.py"),
    Path("tools/__init__.py"),
    Path("utils/logger.py"),
    Path("memory/schedule_example.json"),
    Path("config.example.yml"),
]


def check_python() -> bool:
    print(f"Python version: {sys.version}")
    if sys.version_info < (3, 10):
        print("Python 3.10 or higher is required.")
        return False
    return True


def check_modules() -> bool:
    print("\nChecking required Python modules:")
    missing = []
    for module_name, display_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"  [OK] {display_name}: {version}")
        except Exception:
            print(f"  [MISSING] {display_name}")
            missing.append(display_name)

    if missing:
        print("\nInstall missing dependencies with:")
        print("  pip install -r requirements.txt")
        return False
    return True


def check_paths() -> bool:
    print("\nChecking critical project files:")
    missing = []
    for path in CRITICAL_PATHS:
        if path.exists():
            print(f"  [OK] {path}")
        else:
            print(f"  [MISSING] {path}")
            missing.append(path)
    return not missing


def main() -> int:
    print("=" * 70)
    print("Scholarly Video Abstract Generation Environment Checker")
    print("=" * 70)

    checks = [
        check_python(),
        check_modules(),
        check_paths(),
    ]

    if all(checks):
        print("\nEnvironment check passed.")
        print("Next step:")
        print(
            "  python run_paper2video.py --input_pdf <paper.pdf> "
            "--work_dir <work_dir> --out_dir <out_dir> --config config.yml"
        )
        return 0

    print("\nEnvironment check failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
