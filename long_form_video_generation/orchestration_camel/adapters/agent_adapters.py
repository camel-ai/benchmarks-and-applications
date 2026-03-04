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
Adapters wrapping existing CAMEL societies and generators into BaseTool.
These are minimal stubs to let the orchestrator compose them; you can extend
logic/validation as needed.
"""

import json
import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, List
from pydantic import BaseModel, Field

# Ensure project root is on sys.path so that `tools.*` imports succeed even if
# the script is launched from another working directory.
ROOT_DIR = Path(__file__).resolve().parents[2]  # points to ViMax-main-Camel
root_str = str(ROOT_DIR)
if root_str not in sys.path:
    sys.path.insert(0, root_str)

from orchestration_camel.base_tool import BaseTool  # noqa: E402
from camel_bridge.society_story import run_camel_story_society  # noqa: E402
from camel_bridge.society_characters import run_camel_character_society  # noqa: E402
from camel_bridge.society_storyboard import run_camel_storyboard_society  # noqa: E402
from camel_bridge.society_reference_images import run_camel_reference_society  # noqa: E402

# Guarded imports for toolkits; fall back to stub if env path resolution fails.
try:
    from tools.image_generator.camel_image import CamelImageGenerator
except Exception as exc:  # pragma: no cover - defensive
    logging.warning("Falling back to stub CamelImageGenerator: %s", exc)

    class CamelImageGenerator:  # type: ignore
        def __init__(self, *args, **kwargs):
            pass

        async def generate_single_image(self, *args, **kwargs):
            raise RuntimeError("CamelImageGenerator unavailable")


try:
    from tools.video_generator.camel_vertex import CamelVertexVideoGenerator
except Exception as exc:  # pragma: no cover - defensive
    logging.warning("Falling back to stub CamelVertexVideoGenerator: %s", exc)

    class CamelVertexVideoGenerator:  # type: ignore
        def __init__(self, *args, **kwargs):
            pass

        async def generate_single_video(self, *args, **kwargs):
            raise RuntimeError("CamelVertexVideoGenerator unavailable")


def _load_shots(shots_path: str) -> List[Dict[str, Any]]:
    try:
        with open(shots_path, "r", encoding="utf-8") as f:
            shots = json.load(f)
        if isinstance(shots, dict):
            shots = shots.get("shots", [])
        if not isinstance(shots, list):
            return []
        return shots
    except Exception as exc:
        logging.warning("Failed to load shots from %s: %s", shots_path, exc)
        return []


class StorySocietyTool(BaseTool):
    """Generate story text via CAMEL story society."""

    class InputSchema(BaseModel):
        idea: str = Field(description="Core idea or user input text")
        user_requirement: str = Field(description="Constraints or requirements")
        style: str = Field(description="Visual/style hints")
        working_dir: str = Field(description="Directory to save outputs")

    class OutputSchema(BaseModel):
        story_path: str = Field(description="Path to saved story txt")

    async def execute(
        self, idea: str, user_requirement: str, style: str, working_dir: str
    ) -> Dict[str, Any]:
        out_path = Path(working_dir) / "camel_society_story.txt"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        success = await asyncio.to_thread(
            run_camel_story_society,
            idea,
            user_requirement,
            style,
            out_path,
        )
        if not success:
            raise RuntimeError("CAMEL story society failed")
        return {"story_path": str(out_path)}


class ScriptWriterTool(BaseTool):
    """Lightweight script writing step (refines story into script)."""

    class InputSchema(BaseModel):
        story_path: str = Field(description="Path to story txt")
        user_requirement: str = Field(description="Constraints or requirements")
        style: str = Field(description="Visual/style hints")
        working_dir: str = Field(description="Directory to save outputs")

    class OutputSchema(BaseModel):
        script_path: str = Field(description="Path to saved script txt")

    async def execute(
        self, story_path: str, user_requirement: str, style: str, working_dir: str
    ) -> Dict[str, Any]:
        script_path = Path(working_dir) / "camel_script.txt"
        try:
            story_text = Path(story_path).read_text(encoding="utf-8")
        except Exception:
            story_text = ""
        header = (
            "### Script (auto-derived from story)\n"
            f"# Requirements: {user_requirement.strip()}\n"
            f"# Style: {style.strip()}\n\n"
        )
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text(header + story_text, encoding="utf-8")
        return {"script_path": str(script_path)}


class CharacterSocietyTool(BaseTool):
    """Extract characters via CAMEL character society."""

    class InputSchema(BaseModel):
        story_path: str = Field(description="Path to story txt")
        working_dir: str = Field(description="Directory to save outputs")

    class OutputSchema(BaseModel):
        characters_path: str = Field(description="Path to saved characters.json")

    async def execute(self, story_path: str, working_dir: str) -> Dict[str, Any]:
        story_text = Path(story_path).read_text(encoding="utf-8")
        out_path = Path(working_dir) / "camel_society_characters.json"
        success = await asyncio.to_thread(
            run_camel_character_society,
            story_text,
            "",
            out_path,
        )
        if not success:
            raise RuntimeError("CAMEL character society failed")
        return {"characters_path": str(out_path)}


class StoryboardSocietyTool(BaseTool):
    """Generate storyboard/shots via CAMEL storyboard society."""

    class InputSchema(BaseModel):
        script_path: str = Field(description="Path to script JSON or story txt")
        characters_path: str = Field(description="Path to characters.json")
        user_requirement: str = Field(description="Constraints or requirements")
        working_dir: str = Field(description="Directory to save outputs")
        max_scenes: int = Field(default=1, description="Optional scene cap")

    class OutputSchema(BaseModel):
        storyboard_path: str = Field(
            description="Path to camel_society_storyboard.json"
        )
        shots_path: str = Field(description="Alias of storyboard_path")

    async def execute(
        self,
        script_path: str,
        characters_path: str,
        user_requirement: str,
        working_dir: str,
        max_scenes: int = 1,
    ) -> Dict[str, Any]:
        with open(script_path, "r", encoding="utf-8") as f:
            script_data = f.read()
        try:
            script_obj = json.loads(script_data)
            script_str = json.dumps(script_obj, ensure_ascii=False)
        except json.JSONDecodeError:
            script_str = script_data

        with open(characters_path, "r", encoding="utf-8") as f:
            characters = json.load(f)
        # Normalize characters payload; handle dict/list/str gracefully.
        if isinstance(characters, dict):
            characters = characters.get("characters", [])
        if not isinstance(characters, list):
            characters = []
        character_payload = []
        for idx, c in enumerate(characters):
            if isinstance(c, dict):
                character_payload.append(
                    {
                        "name": c.get(
                            "identifier_in_scene", c.get("name", f"Character {idx}")
                        ),
                        "static_features": c.get("static_features", ""),
                        "dynamic_features": c.get("dynamic_features", ""),
                    }
                )
            else:
                # Skip non-dict entries
                continue

        out_path = Path(working_dir) / "camel_society_storyboard.json"
        success = await asyncio.to_thread(
            run_camel_storyboard_society,
            script_str,
            character_payload,
            user_requirement,
            out_path,
        )
        if not success:
            # Fallback: write a minimal storyboard so orchestrator can continue.
            logging.warning(
                "CAMEL storyboard society failed; writing fallback storyboard."
            )
            fallback_shot = {
                "description": (
                    script_str[:300] or "Placeholder shot from CAMEL fallback"
                ),
                "scene": "default",
                "prompt": user_requirement or "No user requirements provided.",
            }
            fallback_payload = {
                "shots": [fallback_shot],
                "metadata": {"fallback": True},
            }
            out_path.write_text(
                json.dumps(fallback_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return {
                "storyboard_path": str(out_path),
                "shots_path": str(out_path),
            }
        return {
            "storyboard_path": str(out_path),
            "shots_path": str(out_path),
        }


class ReferenceSocietyTool(BaseTool):
    """Select references/prompts via CAMEL reference society (stub)."""

    class InputSchema(BaseModel):
        shots_path: str = Field(description="Path to shots/storyboard JSON")
        working_dir: str = Field(description="Directory to save outputs")

    class OutputSchema(BaseModel):
        reference_prompts: str = Field(description="Path to reference selection JSON")

    async def execute(self, shots_path: str, working_dir: str) -> Dict[str, Any]:
        """
        Build a lightweight reference selection:
        - Try CAMEL reference society.
        - Fallback: pick first frame prompts per shot.
        """
        out_path = Path(working_dir) / "camel_society_reference.json"
        shots = _load_shots(shots_path)

        # Prepare minimal candidates for CAMEL society
        candidates = []
        for idx, shot in enumerate(shots):
            candidates.append(
                {
                    "index": idx,
                    "text": (shot.get("description") or shot.get("prompt") or ""),
                }
            )

        success = False
        if shots:
            try:
                first_shot = shots[0]
                frame_description = (
                    first_shot.get("description") or first_shot.get("prompt") or ""
                )
                success = await asyncio.to_thread(
                    run_camel_reference_society,
                    0,
                    "keyframe",
                    frame_description,
                    candidates,
                    out_path,
                )
            except Exception as exc:
                logging.warning("Reference society exception: %s", exc)
                success = False

        if not success:
            payload = {
                "reference_indices": list(range(min(3, len(shots)))),
                "text_prompt": "Use prior shots as visual guidance; stay consistent across shots (lighting, costumes, props).",
            }
            out_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return {"reference_prompts": str(out_path)}


class CamelImageGeneratorTool(BaseTool):
    """Generate keyframes via CAMEL image toolkit."""

    class InputSchema(BaseModel):
        shots_path: str = Field(description="Path to shots/storyboard JSON")
        references: str = Field(description="Path to reference selection JSON")
        working_dir: str = Field(description="Output directory")
        model: str = Field(default="dall-e-3", description="Image model name")

    class OutputSchema(BaseModel):
        keyframe_paths: List[str] = Field(
            description="List of generated keyframe paths"
        )

    def __init__(self):
        self.generator = CamelImageGenerator()

    async def execute(
        self,
        shots_path: str,
        references: str,
        working_dir: str,
        model: str = "dall-e-3",
    ) -> Dict[str, Any]:
        keyframes: List[str] = []
        shots = _load_shots(shots_path)

        ref_prompt = ""
        if references and Path(references).exists():
            try:
                ref_payload = json.loads(Path(references).read_text(encoding="utf-8"))
                ref_prompt = ref_payload.get("text_prompt", "")
            except Exception as exc:
                logging.warning(
                    "Failed to load reference prompts %s: %s", references, exc
                )
                ref_prompt = ""

        # If no shots, early return
        if not shots:
            return {"keyframe_paths": keyframes}

        # Generate one keyframe per shot (lightweight loop)
        try:
            generator = CamelImageGenerator(model=model, working_directory=working_dir)
        except Exception as exc:
            logging.warning("CAMEL image generator init failed: %s", exc)
            return {"keyframe_paths": keyframes}

        for idx, shot in enumerate(shots):
            prompt = shot.get("description") or shot.get("prompt") or ""
            if not prompt:
                continue
            if ref_prompt:
                prompt = f"{prompt}\nReference hints: {ref_prompt}"
            try:
                image_output = await generator.generate_single_image(prompt=prompt)
                image_path = Path(working_dir) / f"camel_keyframe_{idx}.png"
                image_output.save(image_path)
                keyframes.append(str(image_path))
            except Exception as exc:
                logging.warning(
                    "CAMEL image generation failed for shot %s: %s", idx, exc
                )
                continue

        return {"keyframe_paths": keyframes}


class CamelVertexVideoGeneratorTool(BaseTool):
    """Generate video clips via CAMEL Vertex toolkit."""

    class InputSchema(BaseModel):
        shots_path: str = Field(description="Path to shots/storyboard JSON")
        references: str = Field(description="Path to reference selection JSON")
        working_dir: str = Field(description="Output directory")
        duration: int = Field(default=5, description="Clip duration seconds")

    class OutputSchema(BaseModel):
        video_paths: List[str] = Field(description="List of generated video paths")

    def __init__(self):
        self.generator = CamelVertexVideoGenerator()

    async def execute(
        self, shots_path: str, references: str, working_dir: str, duration: int = 5
    ) -> Dict[str, Any]:
        video_paths: List[str] = []
        shots = _load_shots(shots_path)

        if not shots:
            return {"video_paths": video_paths}

        # If required credentials are missing, skip generation gracefully.
        if not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
            logging.warning(
                "CAMEL Vertex video generator skipped: missing GOOGLE_APPLICATION_CREDENTIALS."
            )
            return {"video_paths": video_paths}

        ref_prompt = ""
        if references and Path(references).exists():
            try:
                ref_payload = json.loads(Path(references).read_text(encoding="utf-8"))
                ref_prompt = ref_payload.get("text_prompt", "")
            except Exception as exc:
                logging.warning(
                    "Failed to load reference prompts %s: %s", references, exc
                )
                ref_prompt = ""

        try:
            generator = CamelVertexVideoGenerator()
        except Exception as exc:
            logging.warning("CAMEL Vertex video generator init failed: %s", exc)
            return {"video_paths": video_paths}

        for idx, shot in enumerate(shots):
            prompt = shot.get("description") or shot.get("prompt") or ""
            if not prompt:
                continue
            if ref_prompt:
                prompt = f"{prompt}\nReference hints: {ref_prompt}"
            try:
                output = await generator.generate_single_video(
                    prompt=prompt, reference_image_paths=[]
                )
                # If URL, just record; if local path, ensure it exists.
                if hasattr(output, "data") and output.data:
                    video_paths.append(str(output.data))
            except Exception as exc:
                logging.warning(
                    "CAMEL video generation failed for shot %s: %s", idx, exc
                )
                continue

        return {"video_paths": video_paths}


class BenchLoaderTool(BaseTool):
    """
    Load pre-authored benchmark/sample data (e.g., ViStoryBench) and normalize it
    into the same shots/characters files expected by downstream tools.
    """

    class InputSchema(BaseModel):
        bench_path: str = Field(
            description="Path to bench JSON file or single-sample JSON"
        )
        working_dir: str = Field(description="Directory to save normalized outputs")
        max_shots: int = Field(
            default=50, description="Optional cap on number of shots"
        )

    class OutputSchema(BaseModel):
        storyboard_path: str = Field(
            description="Path to normalized storyboard JSON (with shots list)"
        )
        shots_path: str = Field(description="Alias of storyboard_path")
        characters_path: str | None = Field(
            default=None, description="Optional characters JSON if provided"
        )
        script_path: str | None = Field(
            default=None, description="Optional script/story text path if provided"
        )

    def _read_json(self, path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _normalize_shots(self, payload: Any, max_shots: int) -> List[Dict[str, Any]]:
        """
        Accept common shapes:
        - {"shots": [...]} or {"data": {"shots": [...]}}
        - list of shots directly
        Each shot: prefer keys description/prompt/text, scene/title, audio/dialogue.
        """
        if isinstance(payload, dict):
            if "shots" in payload and isinstance(payload["shots"], list):
                shots = payload["shots"]
            elif (
                "data" in payload
                and isinstance(payload["data"], dict)
                and isinstance(payload["data"].get("shots"), list)
            ):
                shots = payload["data"]["shots"]
            else:
                # try flatten single story
                shots = payload.get("storyboard") or payload.get("storyboards") or []
        elif isinstance(payload, list):
            shots = payload
        else:
            shots = []

        normalized: List[Dict[str, Any]] = []
        for idx, shot in enumerate(shots):
            if idx >= max_shots:
                break
            visual = ""
            audio = ""
            scene = None
            if isinstance(shot, dict):
                visual = (
                    shot.get("visual_desc")
                    or shot.get("description")
                    or shot.get("prompt")
                    or shot.get("text")
                    or ""
                )
                audio = (
                    shot.get("audio_desc")
                    or shot.get("dialogue")
                    or shot.get("audio")
                    or ""
                )
                scene = shot.get("scene") or shot.get("title")
            else:
                visual = str(shot)
            if not visual:
                continue
            normalized.append(
                {
                    "idx": idx,
                    "scene": scene or f"Scene {idx + 1}",
                    "description": visual,
                    "audio": audio,
                }
            )
        return normalized

    def _maybe_characters(self, payload: Any) -> List[Dict[str, Any]]:
        if isinstance(payload, dict):
            chars = payload.get("characters") or payload.get("cast") or []
            if isinstance(chars, list):
                return [c for c in chars if isinstance(c, dict)]
        return []

    async def execute(
        self, bench_path: str, working_dir: str, max_shots: int = 50
    ) -> Dict[str, Any]:
        path = Path(bench_path)
        if not path.exists():
            raise FileNotFoundError(f"Bench file not found: {bench_path}")

        payload = await asyncio.to_thread(self._read_json, path)
        shots = self._normalize_shots(payload, max_shots=max(1, max_shots))
        if not shots:
            raise ValueError("No shots parsed from bench payload.")

        Path(working_dir).mkdir(parents=True, exist_ok=True)
        storyboard_path = Path(working_dir) / "bench_storyboard.json"
        storyboard_path.write_text(
            json.dumps({"shots": shots}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        characters_payload = self._maybe_characters(payload)
        characters_path: str | None = None
        if characters_payload:
            characters_path_obj = Path(working_dir) / "bench_characters.json"
            characters_path_obj.write_text(
                json.dumps(
                    {"characters": characters_payload}, ensure_ascii=False, indent=2
                ),
                encoding="utf-8",
            )
            characters_path = str(characters_path_obj)

        script_path: str | None = None
        if isinstance(payload, dict):
            story_text = (
                payload.get("story") or payload.get("script") or payload.get("summary")
            )
            if story_text:
                script_path_obj = Path(working_dir) / "bench_story.txt"
                script_path_obj.write_text(str(story_text), encoding="utf-8")
                script_path = str(script_path_obj)

        return {
            "storyboard_path": str(storyboard_path),
            "shots_path": str(storyboard_path),
            "characters_path": characters_path,
            "script_path": script_path,
        }
