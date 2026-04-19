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
from pydantic import BaseModel, Field
from typing import List, Optional


class Camera(BaseModel):
    idx: int = Field(
        description="The index of the camera in the scene, starting from 0.",
    )

    active_shot_idxs: List[int] = Field(
        description="The indices of the shots that the camera can film.",
    )

    parent_cam_idx: Optional[int] = Field(
        default=None,
        description="The index of the parent camera. If the camera has no parent, set this to None.",
    )

    parent_shot_idx: Optional[int] = Field(
        default=None,
        description="The index of the dependent shot. If the camera has no parent, set this to None.",
    )

    reason: Optional[str] = Field(
        default=None,
        description="The reason for the selection of the parent camera. If the camera has no parent, set this to None.",
    )

    parent_shot_idx: Optional[int] = Field(
        default=None,
        description="The index of the dependent shot. If the camera has no parent, set this to None.",
    )

    is_parent_fully_covers_child: Optional[bool] = Field(
        default=None,
        description="Whether the parent camera fully covers the child camera's content. If the camera has no parent, set this to None.",
    )

    missing_info: Optional[str] = Field(
        default=None,
        description="The missing information in the child shot that is not covered by the parent shot. If the parent shot fully covers the child shot, set this to None.",
    )
