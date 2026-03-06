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

from typing import Optional, Type

from . import ensure_camel_on_path

_IMAGE_TOOLKIT_CLS: Optional[Type] = None
_IMAGE_TOOLKIT_FAILED = False
_VIDEO_TOOLKIT_CLS: Optional[Type] = None
_VIDEO_TOOLKIT_FAILED = False
_SORA_TOOLKIT_CLS: Optional[Type] = None
_SORA_TOOLKIT_FAILED = False


def _import_toolkit(path: str, attr: str) -> Optional[Type]:
    ensure_camel_on_path()
    module = None
    try:
        module = __import__(path, fromlist=[attr])  # type: ignore
        return getattr(module, attr)
    except Exception as exc:  # pragma: no cover - import guard
        print(f"[Camel] Failed to load {attr} from {path}: {exc}")
        return None


def get_camel_image_toolkit_class() -> Optional[Type]:
    """
    Returns the CAMEL ImageGenToolkit class if available. Automatically
    adjusts sys.path so the vendored camel package can be imported.
    """

    global _IMAGE_TOOLKIT_CLS, _IMAGE_TOOLKIT_FAILED
    if _IMAGE_TOOLKIT_CLS or _IMAGE_TOOLKIT_FAILED:
        return _IMAGE_TOOLKIT_CLS

    cls = _import_toolkit("camel.toolkits.image_generation_toolkit", "ImageGenToolkit")
    if cls is None:
        _IMAGE_TOOLKIT_FAILED = True
        return None
    _IMAGE_TOOLKIT_CLS = cls
    return _IMAGE_TOOLKIT_CLS


def get_camel_vertex_toolkit_class() -> Optional[Type]:
    """
    Returns the CAMEL VertexAIVeoToolkit class if available.
    """

    global _VIDEO_TOOLKIT_CLS, _VIDEO_TOOLKIT_FAILED
    if _VIDEO_TOOLKIT_CLS or _VIDEO_TOOLKIT_FAILED:
        return _VIDEO_TOOLKIT_CLS

    cls = _import_toolkit("camel.toolkits.vertex_ai_veo_toolkit", "VertexAIVeoToolkit")
    if cls is None:
        _VIDEO_TOOLKIT_FAILED = True
        return None
    _VIDEO_TOOLKIT_CLS = cls
    return _VIDEO_TOOLKIT_CLS


def get_camel_sora_toolkit_class() -> Optional[Type]:
    """
    Returns the CAMEL SoraVideoToolkit class if available.
    """

    global _SORA_TOOLKIT_CLS, _SORA_TOOLKIT_FAILED
    if _SORA_TOOLKIT_CLS or _SORA_TOOLKIT_FAILED:
        return _SORA_TOOLKIT_CLS

    cls = _import_toolkit("camel.toolkits.sora_video_toolkit", "SoraVideoToolkit")
    if cls is None:
        _SORA_TOOLKIT_FAILED = True
        return None
    _SORA_TOOLKIT_CLS = cls
    return _SORA_TOOLKIT_CLS
