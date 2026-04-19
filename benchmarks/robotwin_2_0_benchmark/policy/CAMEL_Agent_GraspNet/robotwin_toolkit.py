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
"""High-level CAMEL toolkit for RoboTwin dual-arm control.

This toolkit wraps RoboTwin's task_env API into CAMEL FunctionTools so that
a ChatAgent can autonomously perceive the scene and command both robot arms.

Perception tools
----------------
- observe_all            : RGB images from all cameras + stitched panorama
- observe_single_camera  : single camera frame
- observe_robot_state    : end-effector poses + gripper states
- observe_and_grasp      : fused point cloud → GraspNet service → grasp candidates

Grasp selection
---------------
- select_nearest_grasp   : pick the highest-quality grasp closest to a reference point

Action tools
------------
- move_delta             : Cartesian translation (relative)
- rotate_delta           : Euler rotation (relative)
- control_gripper        : open / close gripper
- grasp_at_pose          : full grasp sequence with smooth approach
- reset_home             : return both arms to safe home pose
"""

import os
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import transforms3d as t3d
from scipy.spatial.transform import Rotation as R, Slerp

from camel.toolkits.base import BaseToolkit
from camel.toolkits.function_tool import FunctionTool


class RobotWinToolkit(BaseToolkit):
    """CAMEL toolkit that exposes RoboTwin controls to a ChatAgent."""

    def __init__(
        self,
        task_env: Any,
        timeout: Optional[float] = None,
        graspnet_service_url: Optional[str] = None,
        graspnet_timeout: float = 30.0,
    ) -> None:
        super().__init__(timeout=timeout)
        self.task_env = task_env
        self._step_count = 0
        self._cached_observation: Optional[Dict[str, Any]] = None

        base_url = graspnet_service_url or os.getenv(
            "GRASPNET_SERVICE_URL", "http://localhost:8000"
        )
        self._graspnet_service_url = base_url.rstrip("/")
        self._graspnet_timeout = graspnet_timeout

    # ------------------------------------------------------------------
    # Observation tools
    # ------------------------------------------------------------------

    def observe_all(self) -> Dict[str, Any]:
        """Get RGB images from all available RoboTwin cameras.

        Returns:
            Dict with keys: observer, head, left, front, right, stitched.
            Each value is a numpy array (H, W, 3) in uint8.
        """
        obs_raw = self.task_env.get_obs()
        observation_dict = obs_raw.get("observation", {})

        images = {
            "observer": self.task_env.cameras.get_observer_rgb(),
            "head": observation_dict["head_camera"]["rgb"],
            "left": observation_dict["left_camera"]["rgb"],
            "front": observation_dict["front_camera"]["rgb"],
            "right": observation_dict["right_camera"]["rgb"],
        }

        black = np.zeros_like(images["observer"])
        images["stitched"] = np.vstack(
            [
                np.hstack([images["observer"], images["head"], black]),
                np.hstack([images["left"], images["front"], images["right"]]),
            ]
        )

        self._cached_observation = {"images": images}
        return self._cached_observation

    def observe_single_camera(self, camera_name: str) -> Dict[str, Any]:
        """Get RGB frame from a single camera.

        Args:
            camera_name: One of 'observer', 'head', 'left', 'front', 'right'.

        Returns:
            Dict with key 'image' containing the RGB frame.
        """
        obs = self._cached_observation or self.observe_all()
        return {"image": obs["images"][camera_name]}

    def observe_robot_state(self) -> Dict[str, Any]:
        """Get current state of both robot arms.

        Returns:
            Dict with structure::

                {
                    "left":  {"position": [x,y,z], "quaternion": [qw,qx,qy,qz], "gripper": float},
                    "right": {"position": [x,y,z], "quaternion": [qw,qx,qy,qz], "gripper": float},
                }

            position is in metres; quaternion is [w,x,y,z]; gripper 0=closed, 1=open.
        """
        left_pose = np.asarray(self.task_env.get_arm_pose("left"), dtype=np.float64)
        right_pose = np.asarray(self.task_env.get_arm_pose("right"), dtype=np.float64)
        left_gripper = float(self.task_env.robot.get_left_gripper_val())
        right_gripper = float(self.task_env.robot.get_right_gripper_val())

        return {
            "left": {
                "position": left_pose[:3].tolist(),
                "quaternion": left_pose[3:].tolist(),
                "gripper": left_gripper,
            },
            "right": {
                "position": right_pose[:3].tolist(),
                "quaternion": right_pose[3:].tolist(),
                "gripper": right_gripper,
            },
        }

    def observe_and_grasp(self) -> Dict[str, Any]:
        """Capture fused point cloud and retrieve GraspNet grasp proposals.

        Requires the GraspNet service to be running (see README).

        Returns:
            Dict::

                {
                    "grasps": [
                        {"position": [x,y,z], "orientation": [qw,qx,qy,qz],
                         "score": float, "width": float},
                        ...
                    ],
                    "task_id": str,
                }
        """
        _combine_key = "conbine"  # codespell:ignore conbine  (RoboTwin's own typo)
        combine = bool(getattr(self.task_env, "data_type", {}).get(_combine_key, False))
        raw_pcd = self.task_env.cameras.get_pcd(if_combine=combine)

        if raw_pcd is None or raw_pcd.size == 0:
            return {"grasps": [], "task_id": None}

        raw_pcd = np.asarray(raw_pcd, dtype=np.float32)
        points = raw_pcd[:, :3]
        colors = raw_pcd[:, 3:6] if raw_pcd.shape[1] >= 6 else None

        if colors is not None:
            colors_arr = colors.astype(np.float32)
            max_val = float(np.max(colors_arr))
            if max_val > 1.0:
                colors_arr = colors_arr / 255.0
            colors = np.clip(colors_arr, 0.0, 1.0)

        payload: Dict[str, Any] = {"points": points.tolist()}
        if colors is not None:
            payload["colors"] = colors.tolist()

        endpoint = f"{self._graspnet_service_url}/api/predict"
        response = requests.post(endpoint, json=payload, timeout=self._graspnet_timeout)
        response.raise_for_status()
        return response.json()

    # ------------------------------------------------------------------
    # Action tools
    # ------------------------------------------------------------------

    def move_delta(self, arm: str, dx: float, dy: float, dz: float) -> Dict[str, Any]:
        """Move end-effector by a Cartesian offset (world frame).

        Args:
            arm: 'left', 'right', or 'both'.
            dx: Forward/backward offset in metres (+ = forward).
            dy: Lateral offset in metres (+ = left).
            dz: Vertical offset in metres (+ = up).

        Returns:
            Dict with 'success' and 'step' count.
        """
        arm_tag = arm.lower()
        delta_quat = [1, 0, 0, 0]
        left_grip = float(self.task_env.robot.get_left_gripper_val())
        right_grip = float(self.task_env.robot.get_right_gripper_val())

        if arm_tag == "both":
            action = [
                dx,
                dy,
                dz,
                *delta_quat,
                left_grip,
                dx,
                dy,
                dz,
                *delta_quat,
                right_grip,
            ]
        elif arm_tag == "left":
            action = [
                dx,
                dy,
                dz,
                *delta_quat,
                left_grip,
                0,
                0,
                0,
                *delta_quat,
                right_grip,
            ]
        else:
            action = [
                0,
                0,
                0,
                *delta_quat,
                left_grip,
                dx,
                dy,
                dz,
                *delta_quat,
                right_grip,
            ]

        self._take_action(action, action_type="delta_ee")
        return {"success": True, "step": self._step_count}

    def rotate_delta(
        self, arm: str, droll: float, dpitch: float, dyaw: float
    ) -> Dict[str, Any]:
        """Rotate end-effector by Euler increments (intrinsic XYZ, radians).

        Args:
            arm: 'left', 'right', or 'both'.
            droll:  Rotation about X axis (radians).
            dpitch: Rotation about Y axis (radians).
            dyaw:   Rotation about Z axis (radians).

        Returns:
            Dict with 'success' and 'step' count.
        """
        arm_tag = arm.lower()
        delta_quat = list(t3d.euler.euler2quat(droll, dpitch, dyaw, axes="sxyz"))
        unit_quat = [1, 0, 0, 0]
        left_grip = float(self.task_env.robot.get_left_gripper_val())
        right_grip = float(self.task_env.robot.get_right_gripper_val())

        if arm_tag == "both":
            action = [0, 0, 0, *delta_quat, left_grip, 0, 0, 0, *delta_quat, right_grip]
        elif arm_tag == "left":
            action = [0, 0, 0, *delta_quat, left_grip, 0, 0, 0, *unit_quat, right_grip]
        else:
            action = [0, 0, 0, *unit_quat, left_grip, 0, 0, 0, *delta_quat, right_grip]

        self._take_action(action, action_type="delta_ee")
        return {"success": True, "step": self._step_count}

    def control_gripper(self, arm: str, action: str) -> Dict[str, Any]:
        """Open or close a gripper.

        Args:
            arm:    'left', 'right', or 'both'.
            action: 'open' or 'close'.

        Returns:
            Dict with 'success' and 'step' count.
        """
        arm_tag = arm.lower()
        target = 1.0 if action.lower() == "open" else 0.0
        delta_quat = [1, 0, 0, 0]
        left_grip = float(self.task_env.robot.get_left_gripper_val())
        right_grip = float(self.task_env.robot.get_right_gripper_val())

        if arm_tag == "both":
            action_vec = [0, 0, 0, *delta_quat, target, 0, 0, 0, *delta_quat, target]
        elif arm_tag == "left":
            action_vec = [
                0,
                0,
                0,
                *delta_quat,
                target,
                0,
                0,
                0,
                *delta_quat,
                right_grip,
            ]
        else:
            action_vec = [0, 0, 0, *delta_quat, left_grip, 0, 0, 0, *delta_quat, target]

        self._take_action(action_vec, action_type="delta_ee")
        return {"success": True, "step": self._step_count}

    def grasp_at_pose(
        self,
        arm: str,
        position: List[float],
        quaternion: List[float],
    ) -> Dict[str, Any]:
        """Execute a grasp at the given pose with a smooth pre-grasp approach.

        Approach sequence:
        1. Move to pre-grasp pose 1 (20 cm approach along tool X axis).
        2. Move to pre-grasp pose 2 (10 cm approach).
        3. Close gripper.

        Args:
            arm:        'left' or 'right'.
            position:   Target position [x, y, z] in metres.
            quaternion: Target orientation [qw, qx, qy, qz].

        Returns:
            Dict with 'success', 'message', and 'final_step'.
        """
        arm_tag = arm.lower()
        target_pose = np.array([*position, *quaternion], dtype=np.float64)
        pre_pose_1 = self._compute_pose_with_offset(target_pose, offset_x=-0.20)
        pre_pose_2 = self._compute_pose_with_offset(target_pose, offset_x=-0.10)

        self._move_arm_smooth(arm_tag, pre_pose_1, num_steps=20)
        self._move_arm_smooth(arm_tag, pre_pose_2, num_steps=20)
        close_result = self.control_gripper(arm_tag, action="close")

        return {
            "success": True,
            "message": f"{arm_tag} arm grasped at pose",
            "final_step": close_result["step"],
        }

    def reset_home(self, num_steps: int = 80) -> Dict[str, Any]:
        """Return both arms to a safe home configuration.

        Args:
            num_steps: Number of smooth-interpolation steps (default: 80).

        Returns:
            Dict with 'success', 'left_target', 'right_target', and 'steps'.
        """
        left_target = np.array(
            [-0.20, -0.105, 1.0, 0.9238795, 0.0, 0.0, 0.3826834], dtype=np.float64
        )
        right_target = np.array(
            [0.20, -0.105, 1.0, 0.3826834, 0.0, 0.0, 0.9238795], dtype=np.float64
        )
        left_current = np.asarray(self.task_env.get_arm_pose("left"), dtype=np.float64)
        right_current = np.asarray(
            self.task_env.get_arm_pose("right"), dtype=np.float64
        )
        left_traj = self._smooth_transition(left_current, left_target, num_steps)
        right_traj = self._smooth_transition(right_current, right_target, num_steps)
        self._follow_dual_trajectories(left_traj, right_traj)

        return {
            "success": True,
            "left_target": left_target.tolist(),
            "right_target": right_target.tolist(),
            "steps": num_steps,
        }

    def select_nearest_grasp(
        self,
        grasps: List[Dict[str, Any]],
        reference_position: List[float],
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Select the highest-quality grasp nearest to a reference position.

        Filters the top-K candidates by score, then picks the one closest to
        *reference_position* (typically an arm's current position).

        Args:
            grasps:             List from observe_and_grasp()['grasps'].
            reference_position: [x, y, z] reference point in metres.
                                Use robot_state['left']['position'] etc.
            top_k:              Number of top-scoring candidates to consider (default: 10).

        Returns:
            Dict with keys:
                - grasp:            Best grasp dict (or None if no candidates).
                - distance:         Distance to reference in metres.
                - considered_count: Number of high-quality grasps evaluated.
        """
        if not isinstance(grasps, list):
            raise TypeError(f"'grasps' must be a list, got {type(grasps).__name__}.")

        if not grasps:
            return {"grasp": None, "distance": None, "considered_count": 0}

        try:
            ref = np.asarray(reference_position, dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"reference_position must be [x, y, z]. Got: {reference_position}."
            ) from exc

        if ref.shape != (3,):
            raise ValueError(
                f"reference_position must have exactly 3 elements. Got {len(reference_position)}."
            )

        sorted_grasps = sorted(
            grasps, key=lambda g: g.get("score", -float("inf")), reverse=True
        )
        top_grasps = sorted_grasps[:top_k]

        best_grasp = None
        best_distance = np.inf

        for grasp in top_grasps:
            if "position" not in grasp:
                continue
            try:
                pos = np.asarray(grasp["position"], dtype=np.float64)
            except (ValueError, TypeError):
                continue
            if pos.shape != (3,):
                continue
            dist = np.linalg.norm(pos - ref)
            if dist < best_distance:
                best_distance = dist
                best_grasp = grasp

        return {
            "grasp": best_grasp,
            "distance": float(best_distance) if best_grasp else None,
            "considered_count": len(top_grasps),
        }

    # ------------------------------------------------------------------
    # Tool registration
    # ------------------------------------------------------------------

    def get_tools(self) -> List[FunctionTool]:
        """Return all toolkit functions as CAMEL FunctionTools."""
        return [
            FunctionTool(self.observe_all),
            FunctionTool(self.observe_single_camera),
            FunctionTool(self.observe_robot_state),
            FunctionTool(self.observe_and_grasp),
            FunctionTool(self.select_nearest_grasp),
            FunctionTool(self.move_delta),
            FunctionTool(self.rotate_delta),
            FunctionTool(self.control_gripper),
            FunctionTool(self.grasp_at_pose),
            FunctionTool(self.reset_home),
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _take_action(self, action: List[float], action_type: str) -> None:
        self.task_env.take_action(action, action_type=action_type)
        self._step_count += 1
        self._cached_observation = None

    def _move_arm_smooth(
        self, arm: str, target_pose: np.ndarray, num_steps: int = 20
    ) -> None:
        current_pose = np.asarray(self.task_env.get_arm_pose(arm), dtype=np.float64)
        trajectory = self._smooth_transition(current_pose, target_pose, num_steps)
        for pose in trajectory[1:]:
            self._apply_absolute_pose(arm, pose)

    def _apply_absolute_pose(self, arm: str, pose: np.ndarray) -> None:
        left_grip = float(self.task_env.robot.get_left_gripper_val())
        right_grip = float(self.task_env.robot.get_right_gripper_val())

        if arm == "left":
            right_current = np.asarray(
                self.task_env.get_arm_pose("right"), dtype=np.float64
            )
            action = [
                *pose[:3],
                *self._normalize_quat(pose[3:]),
                left_grip,
                *right_current[:3],
                *self._normalize_quat(right_current[3:]),
                right_grip,
            ]
        else:
            left_current = np.asarray(
                self.task_env.get_arm_pose("left"), dtype=np.float64
            )
            action = [
                *left_current[:3],
                *self._normalize_quat(left_current[3:]),
                left_grip,
                *pose[:3],
                *self._normalize_quat(pose[3:]),
                right_grip,
            ]

        self._take_action(action, action_type="ee")

    def _follow_dual_trajectories(
        self,
        left_trajectory: List[np.ndarray],
        right_trajectory: List[np.ndarray],
    ) -> None:
        left_grip = float(self.task_env.robot.get_left_gripper_val())
        right_grip = float(self.task_env.robot.get_right_gripper_val())
        for left_pose, right_pose in zip(left_trajectory[1:], right_trajectory[1:]):
            action = [
                *left_pose[:3],
                *self._normalize_quat(left_pose[3:]),
                left_grip,
                *right_pose[:3],
                *self._normalize_quat(right_pose[3:]),
                right_grip,
            ]
            self._take_action(action, action_type="ee")

    def _smooth_transition(
        self,
        start_pose: np.ndarray,
        end_pose: np.ndarray,
        num_steps: int,
    ) -> List[np.ndarray]:
        """Linearly interpolate position; SLERP for quaternion."""
        if num_steps < 2:
            return [start_pose, end_pose][:num_steps]
        steps = np.linspace(0.0, 1.0, num_steps)
        interp_pos = (1 - steps[:, None]) * start_pose[:3] + steps[:, None] * end_pose[
            :3
        ]
        q_start = start_pose[3:][[1, 2, 3, 0]]
        q_end = end_pose[3:][[1, 2, 3, 0]]
        key_rots = R.from_quat([q_start, q_end])
        slerp = Slerp([0, 1], key_rots)
        interp_quats = slerp(steps).as_quat()[:, [3, 0, 1, 2]]
        return [np.hstack([pos, quat]) for pos, quat in zip(interp_pos, interp_quats)]

    def _compute_pose_with_offset(
        self,
        pose: np.ndarray,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        offset_z: float = 0.0,
    ) -> np.ndarray:
        """Compute new pose by applying a local-frame offset."""
        rot_matrix = t3d.quaternions.quat2mat(pose[3:])
        local_offset = np.array([offset_x, offset_y, offset_z], dtype=np.float64)
        world_offset = rot_matrix @ local_offset
        return np.hstack([pose[:3] + world_offset, pose[3:]])

    def _normalize_quat(self, quat: np.ndarray) -> np.ndarray:
        return quat / np.linalg.norm(quat)
