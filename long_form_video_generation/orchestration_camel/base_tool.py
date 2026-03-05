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
Lightweight BaseTool interface for CAMEL orchestration.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Type, get_origin
from pydantic import BaseModel, ConfigDict


def _get_type_name(annotation: Type) -> str:
    if origin := get_origin(annotation):
        return origin.__name__
    return getattr(annotation, "__name__", str(annotation))


class BaseTool(ABC):
    class BaseInputSchema(BaseModel):
        model_config = ConfigDict(extra="ignore")

    InputSchema: Type[BaseModel] = BaseInputSchema
    OutputSchema: Type[BaseModel]

    @classmethod
    def get_name(cls) -> str:
        return cls.__name__

    @classmethod
    def get_description(cls) -> str:
        return (cls.__doc__ or "").strip()

    @classmethod
    def get_input_schema(cls) -> Dict[str, Dict[str, str]]:
        return {
            field: {
                "type": _get_type_name(info.annotation),
                "description": info.description or "",
            }
            for field, info in cls.InputSchema.model_fields.items()
        }

    @classmethod
    def get_output_schema(cls) -> Dict[str, Dict[str, str]]:
        return {
            field: {
                "type": _get_type_name(info.annotation),
                "description": info.description or "",
            }
            for field, info in cls.OutputSchema.model_fields.items()
        }

    @classmethod
    def get_metadata(cls) -> Dict[str, Any]:
        return {
            "name": cls.get_name(),
            "description": cls.get_description(),
            "input_params": cls.get_input_schema(),
            "output_params": cls.get_output_schema(),
        }

    def validate_inputs(self, **kwargs) -> BaseModel:
        return self.InputSchema(**kwargs)

    def validate_outputs(self, outputs: Dict[str, Any]) -> BaseModel:
        return self.OutputSchema(**outputs)

    @abstractmethod
    async def execute(self, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError

    async def __call__(self, **kwargs) -> Dict[str, Any]:
        validated_inputs = self.validate_inputs(**kwargs)
        outputs = await self.execute(**validated_inputs.model_dump())
        validated_outputs = self.validate_outputs(outputs)
        return validated_outputs.model_dump()
