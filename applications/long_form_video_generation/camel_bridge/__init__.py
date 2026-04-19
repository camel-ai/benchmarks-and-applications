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
Utilities that make the vendored CAMEL framework available to ViMax scripts.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional


def ensure_camel_on_path(extra: Optional[Path] = None) -> Path:
    """
    Append the camel_framework directory to ``sys.path`` so that ``import camel``
    resolves to the upstream CAMEL package.
    """

    repo_root = Path(__file__).resolve().parent
    camel_root = extra or repo_root / "camel_framework"
    if camel_root.exists() and camel_root.is_dir():
        path_str = str(camel_root)
        if path_str not in sys.path:
            sys.path.append(path_str)
    return camel_root


def log_camel_version() -> None:
    """
    Best-effort helper that imports ``camel`` and prints the version.
    """

    try:
        import camel  # type: ignore

        version = getattr(camel, "__version__", "unknown")
        print(f"[Camel] Loaded camel framework (version: {version})")
    except Exception as exc:  # pragma: no cover - informational only
        print(f"[Camel] Unable to import camel package: {exc}")
