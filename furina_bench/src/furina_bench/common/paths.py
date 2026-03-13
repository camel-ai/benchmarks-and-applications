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
from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PACKAGE_ROOT.parent
PROJECT_ROOT = SRC_ROOT.parent


def project_path(*parts: str) -> Path:
    """Build a path inside the furina_bench project root."""
    return PROJECT_ROOT.joinpath(*parts)


def resolve_path(path: str | Path, *bases: str | Path) -> Path:
    """Resolve a possibly relative path against a list of base directories."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate

    search_roots = [Path.cwd(), *[Path(base) for base in bases if base], PROJECT_ROOT]
    for root in search_roots:
        resolved = root / candidate
        if resolved.exists():
            return resolved.resolve()

    if bases:
        return (Path(bases[0]) / candidate).resolve()
    return candidate.resolve()
