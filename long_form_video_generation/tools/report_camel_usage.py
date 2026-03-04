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
Utility script to inspect CAMEL/ViMax hybrid runs.

Usage:
    python tools/report_camel_usage.py --run-dir .working_dir/idea2video_Camel/<timestamp>
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable


def _load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def summarize_run(run_dir: Path) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"run_dir": str(run_dir)}

    camel_struct = run_dir / "camel_structured_scenes.json"
    if camel_struct.exists():
        scenes = json.loads(camel_struct.read_text(encoding="utf-8"))
        payload["camel_structured"] = {
            "scene_count": len(scenes),
            "character_count": len(
                {char for scene in scenes for char in scene.get("characters", [])}
            ),
        }
    else:
        payload["camel_structured"] = {"scene_count": 0, "character_count": 0}

    model_log = run_dir / "model_call_log.jsonl"
    call_rows = list(_load_jsonl(model_log))
    status_counter = Counter(row.get("status", "unknown") for row in call_rows)
    stage_counter = Counter(row.get("stage", "unknown") for row in call_rows)
    payload["model_calls"] = {
        "total": len(call_rows),
        "by_status": dict(status_counter),
        "stages": dict(stage_counter),
    }

    sora_log = run_dir / "sora_call_log.jsonl"
    sora_rows = list(_load_jsonl(sora_log))
    endpoint_by_status: Dict[str, Counter] = defaultdict(Counter)
    for row in sora_rows:
        endpoint = row.get("endpoint", "unknown")
        endpoint_by_status[endpoint][row.get("status", "unknown")] += 1
    payload["video_calls"] = {
        "total": len(sora_rows),
        "by_endpoint": {k: dict(v) for k, v in endpoint_by_status.items()},
    }

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize CAMEL run artifacts.")
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to the working directory for a single run.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    if not run_dir.exists():
        raise SystemExit(f"Run directory {run_dir} does not exist.")

    summary = summarize_run(run_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
