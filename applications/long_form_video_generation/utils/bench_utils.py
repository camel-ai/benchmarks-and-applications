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
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _coalesce(*vals: Optional[str]) -> str:
    for v in vals:
        if v:
            return str(v)
    return ""


def load_bench_payload(bench_path: str, max_shots: int = 50) -> Dict[str, Any]:
    """
    Load a bench/benchmark JSON and normalize to a simple payload:
    {
      "script": str,  # optional, falls back to concatenated shot text
      "shots": [ { "idx": int, "visual_desc": str, "audio_desc": str, "scene": str, "cam_idx": int } ],
      "characters": [ { "identifier_in_scene": str, "is_visible": bool, "static_features": str, "dynamic_features": str } ]
    }
    """
    path = Path(bench_path)
    if not path.exists():
        raise FileNotFoundError(f"Bench file not found: {bench_path}")
    # Handle potential UTF-8 BOM in dataset files (utf-8-sig).
    raw = path.read_text(encoding="utf-8-sig")
    data: Any = json.loads(raw)

    def _extract_shots(obj: Any) -> List[Any]:
        if isinstance(obj, dict):
            if isinstance(obj.get("shots"), list):
                return obj["shots"]
            if isinstance(obj.get("Shots"), list):  # ViStoryBench schema
                return obj["Shots"]
            if isinstance(obj.get("data"), dict) and isinstance(
                obj["data"].get("shots"), list
            ):
                return obj["data"]["shots"]
            if isinstance(obj.get("storyboard"), list):
                return obj["storyboard"]
            if isinstance(obj.get("storyboards"), list):
                return obj["storyboards"]
        if isinstance(obj, list):
            return obj
        return []

    raw_shots = _extract_shots(data)
    shots: List[Dict[str, Any]] = []
    for idx, shot in enumerate(raw_shots):
        if idx >= max_shots:
            break
        visual = ""
        audio = ""
        scene = None
        cam_idx = idx
        if isinstance(shot, dict):
            # ViStoryBench fields (multilingual nested dicts)
            setting_en = ""
            camera_en = ""
            plot_en = ""
            static_en = ""
            if isinstance(shot.get("Setting Description"), dict):
                setting_en = _coalesce(shot["Setting Description"].get("en"))
            if isinstance(shot.get("Shot Perspective Design"), dict):
                camera_en = _coalesce(shot["Shot Perspective Design"].get("en"))
            if isinstance(shot.get("Plot Correspondence"), dict):
                plot_en = _coalesce(shot["Plot Correspondence"].get("en"))
            if isinstance(shot.get("Static Shot Description"), dict):
                static_en = _coalesce(shot["Static Shot Description"].get("en"))

            visual = _coalesce(
                shot.get("visual_desc"),
                shot.get("description"),
                shot.get("prompt"),
                shot.get("text"),
                static_en,
                plot_en,
            )
            # Enrich prompt with setting/camera if available
            extras = []
            if setting_en:
                extras.append(f"Setting: {setting_en}")
            if camera_en:
                extras.append(f"Camera: {camera_en}")
            if extras:
                visual = (
                    f"{visual}\n" + "\n".join(extras) if visual else "\n".join(extras)
                )

            audio = _coalesce(
                shot.get("audio_desc"),
                shot.get("dialogue"),
                shot.get("audio"),
            )
            scene = _coalesce(shot.get("scene"), shot.get("title"), setting_en)
            cam_idx = (
                shot.get("cam_idx", idx)
                if isinstance(shot.get("cam_idx", idx), int)
                else idx
            )
        else:
            visual = str(shot)
        if not visual:
            continue
        shots.append(
            {
                "idx": idx,
                "visual_desc": visual,
                "audio_desc": audio,
                "scene": scene or f"Scene {idx + 1}",
                "cam_idx": cam_idx,
            }
        )

    characters: List[Dict[str, Any]] = []
    if isinstance(data, dict):
        raw_chars = (
            data.get("characters") or data.get("cast") or data.get("Characters") or []
        )
        if isinstance(raw_chars, list):
            for c_idx, entry in enumerate(raw_chars):
                if not isinstance(entry, dict):
                    continue
                characters.append(
                    {
                        "identifier_in_scene": _coalesce(
                            entry.get("identifier_in_scene"),
                            entry.get("name"),
                            entry.get("id"),
                            f"Character {c_idx}",
                        ),
                        "is_visible": bool(entry.get("is_visible", True)),
                        "static_features": _coalesce(
                            entry.get("static_features"),
                            entry.get("appearance"),
                            entry.get("traits"),
                        ),
                        "dynamic_features": _coalesce(
                            entry.get("dynamic_features"),
                            entry.get("actions"),
                            entry.get("behavior"),
                        ),
                    }
                )
        elif isinstance(raw_chars, dict):
            # ViStoryBench schema: dict keyed by character name
            for c_idx, (name, entry) in enumerate(raw_chars.items()):
                if not isinstance(entry, dict):
                    continue
                characters.append(
                    {
                        "identifier_in_scene": _coalesce(
                            entry.get("name_en"),
                            entry.get("name_ch"),
                            name,
                            f"Character {c_idx}",
                        ),
                        "is_visible": True,
                        "static_features": _coalesce(
                            entry.get("prompt_en"),
                            entry.get("prompt_ch"),
                            entry.get("tag"),
                        ),
                        "dynamic_features": _coalesce(entry.get("tag")),
                    }
                )

    script_text = ""
    if isinstance(data, dict):
        script_text = _coalesce(
            data.get("story"),
            data.get("script"),
            data.get("summary"),
            data.get("plot"),
            data.get("Story Overview", {}).get("en")
            if isinstance(data.get("Story Overview"), dict)
            else None,
        )
    if not script_text:
        # Build a compact script from shots
        parts = [f"Shot {s['idx']}: {s['visual_desc']}" for s in shots]
        script_text = "\n".join(parts)

    return {"script": script_text, "shots": shots, "characters": characters}
