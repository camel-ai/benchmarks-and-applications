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
"""Smoke-test client for the GraspNet FastAPI service.

Loads example data from graspnet-baseline, sends two consecutive inference
requests, and prints the top-3 predicted grasps for each.

Requirements
------------
- GraspNet service must be running at http://localhost:8000
- GRASPNET_BASELINE_PATH env var must point to a graspnet-baseline clone that
  contains  doc/example_data/{color.png,depth.png,workspace_mask.png,meta.mat}

Usage
-----
  export GRASPNET_BASELINE_PATH=/path/to/graspnet-baseline
  python test_client.py
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image
import scipy.io as scio

# GRASPNET_BASELINE_PATH must be set to the root of your graspnet-baseline clone.
# The path below is only a fallback for the case where graspnet-baseline sits
# beside benchmarks_and_applications and this file has not been moved elsewhere.
_repo_root = Path(__file__).resolve().parents[5]
_default_baseline = _repo_root / "graspnet-baseline"
ROOT_DIR = Path(os.getenv("GRASPNET_BASELINE_PATH", str(_default_baseline)))

sys.path.append(str(ROOT_DIR / "utils"))

from data_utils import CameraInfo, create_point_cloud_from_depth_image  # noqa: E402


def load_example_data():
    """Load the bundled example point cloud from graspnet-baseline."""
    data_dir = ROOT_DIR / "doc" / "example_data"

    color = np.array(Image.open(data_dir / "color.png"), dtype=np.float32) / 255.0
    depth = np.array(Image.open(data_dir / "depth.png"))
    workspace_mask = np.array(Image.open(data_dir / "workspace_mask.png"))
    meta = scio.loadmat(str(data_dir / "meta.mat"))

    intr = meta["intrinsic_matrix"]
    camera = CameraInfo(
        1280.0,
        720.0,
        intr[0][0],
        intr[1][1],
        intr[0][2],
        intr[1][2],
        meta["factor_depth"],
    )
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)

    mask = workspace_mask & (depth > 0)
    cloud_masked = cloud[mask]
    color_masked = color[mask]

    num_point = 20_000
    n = len(cloud_masked)
    if n >= num_point:
        idxs = np.random.choice(n, num_point, replace=False)
    else:
        idxs = np.concatenate(
            [np.arange(n), np.random.choice(n, num_point - n, replace=True)]
        )

    return cloud_masked[idxs], color_masked[idxs]


def call_api(points: np.ndarray, colors: np.ndarray, label: str) -> None:
    """Send a prediction request and print the top-3 grasps."""
    print(f"\nCalling API: {label}")
    resp = requests.post(
        "http://localhost:8000/api/predict",
        json={"points": points.tolist(), "colors": colors.tolist()},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()

    print(f"  task_id : {data['task_id']}")
    if data["status"] == "completed":
        n = len(data["grasps"])
        t = data["processing_time"]
        print(f"  Result  : {n} grasps in {t:.2f}s")
        for i, g in enumerate(data["grasps"][:3], 1):
            p = g["position"]
            q = g["orientation"]
            s = g["score"]
            print(
                f"  Grasp {i}: pos=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})  "
                f"quat=({q[0]:.3f},{q[1]:.3f},{q[2]:.3f},{q[3]:.3f})  score={s:.3f}"
            )
    else:
        print(f"  FAILED  : {data.get('error', 'unknown error')}")


def main():
    print("Loading example point cloud ...")
    points, colors = load_example_data()
    print(f"Loaded {len(points):,} points")

    call_api(points, colors, "request_1")

    print("\nWaiting 5 s ...")
    time.sleep(5)

    call_api(points, colors, "request_2")

    print("\nSmoke test complete.")


if __name__ == "__main__":
    main()
