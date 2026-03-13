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
"""GraspNet FastAPI service.

Receives a point cloud, runs GraspNet inference, and returns ranked grasp poses.

Environment variables
---------------------
GRASPNET_BASELINE_PATH  Path to the graspnet-baseline repository clone.
                        Defaults to  <this_file>/../../graspnet-baseline
GRASPNET_CHECKPOINT     Path to the model checkpoint file.
                        Defaults to  {GRASPNET_BASELINE_PATH}/checkpoint-rs.tar

Start the service
-----------------
  python graspnet_service.py
  # or
  uvicorn graspnet_service:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import open3d as o3d
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conlist
import transforms3d as t3d

# GRASPNET_BASELINE_PATH must be set to the root of your graspnet-baseline clone.
# The path below is only a fallback for the case where this file has NOT been
# moved into RoboTwin and graspnet-baseline sits beside benchmarks_and_applications.
_repo_root = Path(__file__).resolve().parents[5]
_default_baseline = _repo_root / "graspnet-baseline"
ROOT_DIR = Path(os.getenv("GRASPNET_BASELINE_PATH", str(_default_baseline)))

sys.path.append(str(ROOT_DIR))
sys.path.append(str(ROOT_DIR / "models"))
sys.path.append(str(ROOT_DIR / "utils"))

from database import GraspNetDB  # noqa: E402
from graspnetAPI import GraspGroup  # noqa: E402

Vec3 = conlist(float, min_length=3, max_length=3)
Quaternion = conlist(float, min_length=4, max_length=4)


class PointCloudRequest(BaseModel):
    """Grasp-prediction request payload."""

    points: List[Vec3]  # Nx3 point coordinates
    colors: List[Vec3]  # Nx3 RGB colours in [0, 1]  (required)


class GraspResult(BaseModel):
    """Single grasp prediction."""

    position: Vec3  # [x, y, z] in metres
    orientation: Quaternion  # [qw, qx, qy, qz]
    width: float  # gripper opening width
    score: float  # confidence score


class PredictionResponse(BaseModel):
    """API response for /api/predict."""

    task_id: str
    status: str
    grasps: Optional[List[GraspResult]] = None
    processing_time: Optional[float] = None
    error: Optional[str] = None


app = FastAPI(title="GraspNet Service", version="1.0.0")
graspnet_model = None
db = GraspNetDB()


class GraspNetModel:
    """Thin wrapper around the GraspNet inference graph."""

    def __init__(self, checkpoint_path: str):
        from graspnet import GraspNet, pred_decode

        self.net = GraspNet(
            input_feature_dim=0,
            num_view=300,
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        )
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.net.to(device)
        self.device = device
        self.pred_decode = pred_decode

        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.net.load_state_dict(checkpoint["model_state_dict"])
        self.net.eval()
        print(f"GraspNet model loaded on {device}")

    def predict(
        self, points: np.ndarray, colors: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Run inference on a point cloud.

        Args:
            points: (N, 3) float32 array of XYZ coordinates.
            colors: (N, 3) float32 array of RGB values in [0, 1].  Optional.

        Returns:
            Dict with keys: grasp_group, cloud, num_grasps, points_processed.
        """
        num_point = 20_000
        n = len(points)
        if n >= num_point:
            idxs = np.random.choice(n, num_point, replace=False)
        else:
            idxs = np.concatenate(
                [
                    np.arange(n),
                    np.random.choice(n, num_point - n, replace=True),
                ]
            )

        cloud_sampled = points[idxs]
        color_sampled = colors[idxs] if colors is not None else None

        cloud_tensor = torch.from_numpy(
            cloud_sampled[np.newaxis].astype(np.float32)
        ).to(self.device)
        end_points: Dict[str, Any] = {"point_clouds": cloud_tensor}
        if color_sampled is not None:
            end_points["cloud_colors"] = color_sampled

        with torch.no_grad():
            end_points = self.net(end_points)
            grasp_preds = self.pred_decode(end_points)

        gg_array = grasp_preds[0].detach().cpu().numpy()
        grasp_group = GraspGroup(gg_array)
        grasp_group = grasp_group.nms()
        grasp_group.sort_by_score()

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points.astype(np.float32))
        if colors is not None and len(colors) > 0:
            cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float32))
        else:
            default_color = np.tile(
                np.array([[0.4, 0.6, 0.8]], dtype=np.float32),
                (max(len(points), 1), 1),
            )
            cloud.colors = o3d.utility.Vector3dVector(default_color)

        return {
            "grasp_group": grasp_group,
            "cloud": cloud,
            "num_grasps": len(grasp_group),
            "points_processed": len(cloud_sampled),
        }


@app.on_event("startup")
async def load_model():
    """Load GraspNet model weights at service startup."""
    global graspnet_model

    _default_ckpt = ROOT_DIR / "checkpoint-rs.tar"
    checkpoint_path = os.getenv("GRASPNET_CHECKPOINT", str(_default_ckpt))

    try:
        graspnet_model = GraspNetModel(checkpoint_path)
    except Exception as exc:
        print(f"Failed to load GraspNet model: {exc}")
        raise


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_grasps(request: PointCloudRequest) -> PredictionResponse:
    """Predict grasp poses for the given point cloud.

    Returns ranked grasps synchronously (NMS applied, sorted by score).
    Each result is also persisted to the SQLite database for monitoring.
    """
    if graspnet_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    from datetime import datetime

    task_id = "task_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    request_id = db.add_request(f"API Request {task_id}")

    start_time = time.time()
    grasps = None
    error = None
    data_path = None

    try:
        points_np = np.array(request.points, dtype=np.float32)
        colors_np = (
            np.array(request.colors, dtype=np.float32) if request.colors else None
        )

        result = graspnet_model.predict(points_np, colors_np)
        processing_time = time.time() - start_time

        data_path = _save_prediction_data(
            points_np, colors_np, result["grasp_group"], task_id
        )
        db.update_result(request_id, processing_time, result["num_grasps"], data_path)

        grasps = []
        for i in range(len(result["grasp_group"])):
            g = result["grasp_group"][i]
            quat = t3d.quaternions.mat2quat(g.rotation_matrix)
            grasps.append(
                GraspResult(
                    position=g.translation.tolist(),
                    orientation=quat.tolist(),
                    width=g.width,
                    score=g.score,
                )
            )

    except Exception as exc:
        print(f"Prediction failed: {exc}")
        error = str(exc)
        processing_time = time.time() - start_time
        db.mark_failed(request_id, str(exc))

    return PredictionResponse(
        task_id=task_id,
        status="completed" if error is None else "failed",
        grasps=grasps,
        processing_time=processing_time,
        error=error,
    )


@app.get("/api/stats")
async def get_stats():
    """Return cumulative request statistics from the database."""
    return db.get_stats()


def _save_prediction_data(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    grasp_group: Any,
    task_id: str,
) -> str:
    """Persist point cloud and grasp predictions to a compressed .npz file."""
    data_dir = Path("data/pointclouds")
    data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / f"{task_id}.npz"
    colors_to_save = (
        colors
        if (colors is not None and len(colors) > 0)
        else np.empty((0, 3), dtype=np.float32)
    )
    np.savez_compressed(
        data_path,
        points=points,
        colors=colors_to_save,
        grasp_group=grasp_group.grasp_group_array,
    )
    return str(data_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
