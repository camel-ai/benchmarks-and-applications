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
from typing import List, Literal


class Frame(BaseModel):
    shot_idx: int = Field(
        description="The index of the shot in the sequence, starting from 0."
    )

    frame_type: Literal["first", "last"] = Field(
        description="The type of the frame, 'first' for the first frame of the shot, 'last' for the last frame of the shot."
    )

    cam_idx: int = Field(
        description="The index of the camera used for this frame, starting from 0."
    )

    vis_char_idxs: List[int] = Field(
        description="A list of indices of characters that are visible in this frame, corresponding to the character list provided in the input."
    )
