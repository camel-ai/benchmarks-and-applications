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

import json
import re
from pathlib import Path
from typing import Any

import yaml


JSON_BLOCK_PATTERN = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)
YAML_BLOCK_PATTERN = re.compile(r"```yaml\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def ensure_parent(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: str | Path, data: Any) -> Path:
    target = ensure_parent(path)
    with target.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    return target


def load_yaml(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def save_text(path: str | Path, content: str) -> Path:
    target = ensure_parent(path)
    with target.open("w", encoding="utf-8") as file:
        file.write(content)
    return target


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def read_json_to_string(path: str | Path) -> str:
    return json.dumps(load_json(path), ensure_ascii=False, indent=2)


def read_yaml_to_string(path: str | Path) -> str:
    return yaml.dump(load_yaml(path), allow_unicode=True, sort_keys=False)


def extract_json_from_string(content: str) -> Any:
    match = JSON_BLOCK_PATTERN.search(content)
    raw = match.group(1).strip() if match else content.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            fixed = raw.replace('"\n  "', '",\n  "')
            return json.loads(fixed)
        except json.JSONDecodeError:
            return raw


def extract_yaml_from_string(content: str) -> str:
    match = YAML_BLOCK_PATTERN.search(content)
    if match:
        return match.group(1).strip()
    return content.strip()
