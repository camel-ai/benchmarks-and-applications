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
"""CAMEL Agent Policy for RoboTwin dual-arm manipulation.

This module implements a zero-shot robotic manipulation policy that drives
the RoboTwin dual-arm platform through the CAMEL ChatAgent framework.

Architecture
------------
- A single ChatAgent receives a natural-language task description.
- The agent autonomously calls RobotWinToolkit functions to perceive the
  scene (cameras, robot state, point cloud) and to command the arms.
- One call to execute_task() completes the entire task via internal looping.

Dependencies
------------
camel-ai must be installed (pip install 'camel-ai[all]').
No modification to the camel source tree is required; RobotWinToolkit is
provided locally in robotwin_toolkit.py.
"""

import os
import sys
import yaml
from typing import Any, Dict, Optional
from pathlib import Path

# Add the policy directory to sys.path so that local modules are importable
# (robotwin_toolkit, colored_logger).
# Also add the RoboTwin/policy root so that RoboTwin's own policy utilities
# remain importable after the directory is copied into RoboTwin.
_current_dir = Path(__file__).parent
_policy_root = Path(__file__).resolve().parents[2]

for _p in (_current_dir, _policy_root):
    _p_str = str(_p)
    if _p_str not in sys.path:
        sys.path.insert(0, _p_str)

import camel.responses  # noqa: E402
import camel  # noqa: E402
from camel.agents import ChatAgent  # noqa: E402
from camel.models import OpenAICompatibleModel  # noqa: E402
from camel.messages import BaseMessage  # noqa: E402
from robotwin_toolkit import RobotWinToolkit  # noqa: E402
from colored_logger import CAMEL_AGENT_DEFAULT_LOGGER  # noqa: E402

logger = CAMEL_AGENT_DEFAULT_LOGGER


class CAMELAgentPolicy:
    """Zero-shot dual-arm manipulation policy powered by CAMEL ChatAgent.

    The agent is equipped with RobotWinToolkit and executes an entire
    manipulation task in a single call, with autonomous tool-call loops.

    Args:
        model_config: Model configuration dict (see load_config()).
        task_env:     RoboTwin task environment.  May be None for deferred
                      initialization; call initialize_task_env() before use.
    """

    def __init__(self, model_config: Dict[str, Any], task_env: Optional[Any] = None):
        self.task_env = task_env
        self.model_config = model_config
        self.model = self._create_model(model_config)
        self.task_completed = False

        if task_env is not None:
            self.toolkit = RobotWinToolkit(task_env)
            self.agent = self._create_agent()
        else:
            self.toolkit = None
            self.agent = None

        logger.info(
            f"CAMELAgentPolicy initialized (task_env: {'provided' if task_env else 'deferred'})"
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _create_model(self, config: Dict[str, Any]) -> OpenAICompatibleModel:
        model_type = config["type"]
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_API_BASE_URL")
        logger.info(f"Creating OpenAICompatibleModel: {model_type}")
        return OpenAICompatibleModel(
            model_type=model_type,
            api_key=api_key,
            url=base_url,
            model_config_dict={
                k: config[k] for k in ("temperature", "max_tokens") if k in config
            },
        )

    def _build_system_prompt(self) -> str:
        return """\
You are the control specialist for the RoboTwin dual-arm platform.
Use the RobotWinToolkit functions to perceive, reason, and execute manipulation tasks.

Coordinate frames
-----------------
- World frame : origin at table centre, Z points upward.
- End-effector: X points right, Y forward, Z upward.

Available tools
---------------
Perception:
  observe_all()                        -> RGB images from all cameras + panorama
  observe_single_camera(camera_name)   -> single camera frame
  observe_robot_state()                -> arm poses and gripper states
  observe_and_grasp()                  -> point cloud + GraspNet proposals

Grasp selection:
  select_nearest_grasp(grasps, reference_position, top_k=10)

Control:
  move_delta(arm, dx, dy, dz)          -> Cartesian translation (metres, relative)
  rotate_delta(arm, droll, dpitch, dyaw) -> Euler rotation (radians)
  control_gripper(arm, action)         -> 'open' or 'close'
  grasp_at_pose(arm, position, quaternion) -> full grasp with approach
  reset_home()                         -> return both arms to safe home

Recommended dual-arm grasp workflow
------------------------------------
  result       = observe_and_grasp()
  robot_state  = observe_robot_state()
  left_grasp   = select_nearest_grasp(result['grasps'], robot_state['left']['position'])
  right_grasp  = select_nearest_grasp(result['grasps'], robot_state['right']['position'])
  control_gripper('both', 'open')
  grasp_at_pose('left',  left_grasp['grasp']['position'],  left_grasp['grasp']['orientation'])
  grasp_at_pose('right', right_grasp['grasp']['position'], right_grasp['grasp']['orientation'])
  reset_home()

Guidelines
----------
1. Always observe before acting.
2. Open the gripper before grasping.
3. Use small increments for safety (≈ 0.02 m translation, ≈ 0.1 rad rotation).
4. When the task is complete, state "Task complete" and stop issuing tool calls.

Argument rules
--------------
- Lists such as [x, y, z] must be passed exactly as returned by the source function.
- Never pass None for required numeric arguments; omit optional kwargs instead.
"""

    def _create_agent(self) -> ChatAgent:
        return ChatAgent(
            system_message=self._build_system_prompt(),
            model=self.model,
            tools=[*self.toolkit.get_tools()],
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def initialize_task_env(self, task_env: Any) -> None:
        """Deferred initialization when task_env was not provided at construction.

        Args:
            task_env: RoboTwin task environment instance.
        """
        if self.task_env is not None:
            logger.warning("Task environment already initialized, skipping.")
            return
        logger.info("Initializing task environment and toolkit...")
        self.task_env = task_env
        self.toolkit = RobotWinToolkit(task_env)
        self.agent = self._create_agent()
        logger.info("Task environment initialization complete.")

    def execute_task(self, task_description: str):
        """Execute a full manipulation task from a natural-language description.

        Args:
            task_description: Plain-English description of the task.

        Returns:
            Tuple (response, success_flag) where response is a ChatAgentResponse
            and success_flag is the value of task_env.eval_success.
        """
        if self.task_env is None or self.agent is None:
            raise RuntimeError("Call initialize_task_env() before execute_task().")

        logger.info(f"Starting task: {task_description}")
        self.task_completed = False

        user_message = BaseMessage.make_user_message(
            role_name="User",
            content=task_description,
        )
        response: camel.responses.agent_responses.ChatAgentResponse = self.agent.step(
            user_message
        )

        if not response.msgs:
            raise RuntimeError("Agent returned no response.")

        success_flag = bool(getattr(self.task_env, "eval_success", False))
        return response, success_flag

    def reset(self) -> None:
        """Reset agent conversation history for a new task episode."""
        if self.agent is None:
            self.task_completed = False
            return
        self.agent.reset()
        self.task_completed = False
        logger.info("Agent policy reset.")

    def is_task_completed(self) -> bool:
        return self.task_completed

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model_config": self.model_config,
            "model_type": type(self.model).__name__,
            "task_completed": self.task_completed,
        }


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load model configuration from YAML.

    API credentials (OPENAI_API_KEY, OPENAI_API_BASE_URL) are intentionally
    NOT stored in the YAML file.  Set them as environment variables or via a
    .env file loaded before calling this function.

    Args:
        config_path: Path to a deploy_policy.yml.  Defaults to the one
                     in the same directory as this file.

    Returns:
        The ``model`` section of the YAML as a dict.
    """
    if config_path is None:
        config_path = Path(__file__).parent / "deploy_policy.yml"

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    model_cfg = config.get("model", {})

    # Honour optional CAMEL_MODEL_LOG_ENABLED toggle from config
    if "CAMEL_MODEL_LOG_ENABLED" in model_cfg:
        os.environ["CAMEL_MODEL_LOG_ENABLED"] = str(
            model_cfg["CAMEL_MODEL_LOG_ENABLED"]
        )

    return model_cfg


if __name__ == "__main__":
    print("CAMELAgentPolicy module loaded successfully.")
    print("Usage:")
    print("  config = load_config()")
    print("  policy = CAMELAgentPolicy(config, task_env=...)")
    print("  response, ok = policy.execute_task('Grasp both bottles on the table')")
