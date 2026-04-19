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

import importlib
import inspect
import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Any, Type

from orchestration_camel.base_tool import BaseTool


class CamelToolRegistry:
    """
    Registry for CAMEL/ViMax tools. Supports auto-scanning adapters folder.
    """

    def __init__(self):
        self._registry: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._tool_classes: Dict[str, Type[BaseTool]] = {}
        self._initialized = False

    def register(self, tool_cls: Type[BaseTool]) -> Type[BaseTool]:
        if not issubclass(tool_cls, BaseTool):
            raise TypeError(f"{tool_cls} must subclass BaseTool")
        name = tool_cls.get_name()
        self._registry[name] = tool_cls.get_metadata()
        self._tool_classes[name] = tool_cls
        return tool_cls

    def auto_register(self, package_dir: Path | None = None) -> None:
        if self._initialized:
            return
        tools_dir = package_dir or Path(__file__).parent / "adapters"
        if not tools_dir.exists():
            raise FileNotFoundError(f"Tools directory not found: {tools_dir}")
        base_package = "orchestration_camel.adapters"
        for module_file in tools_dir.glob("**/*.py"):
            if module_file.name.startswith("_"):
                continue
            rel = module_file.relative_to(tools_dir)
            module_path = (
                str(rel).replace("\\", "/").replace(".py", "").replace("/", ".")
            )
            module_name = f"{base_package}.{module_path}"
            try:
                module = importlib.import_module(module_name)
                for _, obj in inspect.getmembers(module):
                    if (
                        inspect.isclass(obj)
                        and issubclass(obj, BaseTool)
                        and obj is not BaseTool
                    ):
                        self.register(obj)
                        print(f"[Camel Registry] registered tool: {obj.get_name()}")
            except Exception as exc:  # pragma: no cover - debug aid
                print(f"[Camel Registry] failed to import {module_name}: {exc}")
        self._initialized = True
        print(f"[Camel Registry] total tools: {len(self._registry)}")

    def get_tool_class(self, name: str) -> Type[BaseTool]:
        if not self._initialized:
            self.auto_register()
        return self._tool_classes[name]

    def to_json(self, indent: int = 2) -> str:
        if not self._initialized:
            self.auto_register()
        sorted_registry = OrderedDict(sorted(self._registry.items()))
        return json.dumps(sorted_registry, ensure_ascii=False, indent=indent)

    def as_dict(self) -> Dict[str, Dict[str, Any]]:
        if not self._initialized:
            self.auto_register()
        return dict(self._registry)
