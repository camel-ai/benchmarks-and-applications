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
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


DEFAULT_REPO_ID = "Tsumugii/FURINA"
DEFAULT_COMPONENT = "all"
DATA_COMPONENTS = {
    "bench": {
        "patterns": ["furina-bench/datasets/*"],
        "destination": Path("furina-bench/datasets"),
    },
    "builder": {
        "patterns": ["furina-builder/character_scene_pool/**"],
        "destination": Path("furina-builder/character_scene_pool"),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download FURINA Bench data assets from Hugging Face.",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help="Hugging Face dataset repository id.",
    )
    parser.add_argument(
        "--component",
        choices=["all", *DATA_COMPONENTS],
        default=DEFAULT_COMPONENT,
        help="Which part of the data to download.",
    )
    parser.add_argument(
        "--target-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Root directory where the downloaded folders will be placed.",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("HF_TOKEN"),
        help="Optional Hugging Face token. Defaults to HF_TOKEN if set.",
    )
    return parser.parse_args()


def resolve_components(component: str) -> list[str]:
    if component == "all":
        return list(DATA_COMPONENTS)
    return [component]


def allow_patterns_for(component: str) -> list[str]:
    patterns: list[str] = []
    for selected in resolve_components(component):
        patterns.extend(DATA_COMPONENTS[selected]["patterns"])
    return patterns


def destination_paths(target_root: Path, component: str) -> list[Path]:
    return [
        target_root / DATA_COMPONENTS[selected]["destination"]
        for selected in resolve_components(component)
    ]


def print_summary(target_root: Path, component: str) -> None:
    print("Download completed.")
    for path in destination_paths(target_root, component):
        print(f"- {path}")


def validate_repo_access(repo_id: str, token: str | None) -> None:
    api = HfApi(token=token)
    api.repo_info(repo_id=repo_id, repo_type="dataset")


def main() -> int:
    args = parse_args()
    target_root = args.target_root.resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    print(f"Downloading `{args.component}` data from `{args.repo_id}`")
    print(f"Target root: {target_root}")

    try:
        validate_repo_access(args.repo_id, args.token)
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=str(target_root),
            allow_patterns=allow_patterns_for(args.component),
            token=args.token,
        )
    except Exception as exc:
        raise SystemExit(
            f"Failed to download data from `{args.repo_id}`: {exc}",
        ) from exc

    print_summary(target_root, args.component)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
