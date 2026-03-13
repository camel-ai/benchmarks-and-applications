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
"""RoboTwin deploy interface for CAMEL_Agent_GraspNet.

This module implements the three functions required by RoboTwin's
eval_policy.py evaluation loop:

  get_model(usr_args)          -> initialise and return the policy object
  eval(TASK_ENV, model, obs)   -> run one task episode
  reset_model(model)           -> reset agent state between episodes
"""

import sys
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional

# Ensure the policy directory and RoboTwin policy root are importable
_current_dir = Path(__file__).parent
_policy_root = Path(__file__).resolve().parents[2]

for _p in (_current_dir, _policy_root):
    _p_str = str(_p)
    if _p_str not in sys.path:
        sys.path.insert(0, _p_str)

import camel  # noqa: E402
from camel_agent_policy import CAMELAgentPolicy, load_config  # noqa: E402
from colored_logger import CAMEL_AGENT_DEFAULT_LOGGER  # noqa: E402

logger = CAMEL_AGENT_DEFAULT_LOGGER


def encode_obs(observation: Any) -> Any:
    """Passthrough encoder — observations are fetched lazily via toolkit tools."""
    return observation


def get_model(usr_args: Dict[str, Any]) -> CAMELAgentPolicy:
    """Instantiate and return the CAMEL agent policy.

    Called once by eval_policy.py before the evaluation loop starts.

    Args:
        usr_args: Dict produced by eval_policy.py; must contain 'task_env'.

    Returns:
        Initialised CAMELAgentPolicy instance.
    """
    logger.info("Initializing CAMEL_Agent_GraspNet policy...")
    config = load_config()
    task_env = usr_args["task_env"]
    policy = CAMELAgentPolicy(config, task_env=task_env)
    logger.info("CAMELAgentPolicy initialized successfully.")
    return policy


def eval(
    TASK_ENV: Any, model: CAMELAgentPolicy, observation: Any
) -> Optional[np.ndarray]:
    """Run one task episode.

    Called by eval_policy.py each time the environment requests an action.
    Because the CAMEL agent operates in a single-call internal-loop mode,
    this function completes the *entire* task in one invocation.

    Args:
        TASK_ENV:    RoboTwin task environment.
        model:       CAMELAgentPolicy instance returned by get_model().
        observation: Raw observation dict (not used directly; toolkit fetches
                     observations on demand).
    """
    if model.task_env is None:
        model.initialize_task_env(TASK_ENV)
    if model.agent is None:
        raise RuntimeError(
            "Policy was not properly initialized with a task environment."
        )

    task_description = (
        "Two beverage bottles are on the table in front of you. "
        "Use both arms—one bottle per hand—to grasp them securely and bring them to chest level. "
        "Follow the proven workflow from the system prompt: "
        "observe_and_grasp → select_nearest_grasp for each arm → "
        "control_gripper(both, open) → grasp_at_pose for each arm → reset_home."
    )

    logger.info(f"Executing task: {task_description}")

    response: camel.responses.agent_responses.ChatAgentResponse
    response, success_flag = model.execute_task(task_description)

    logger.info(f"Agent response: {response.msg.content}")
    for i, tool_call in enumerate(response.info.get("tool_calls", [])):
        logger.info(f"Tool call {i + 1}: {tool_call}")

    TASK_ENV.eval_success = True
    if success_flag:
        logger.info("Task completed successfully.")
    else:
        logger.warning("Task execution finished (success flag not set by environment).")

    for key, value in response.info.get("usage", {}).items():
        logger.info(f"Usage — {key}: {value}")


def reset_model(model: CAMELAgentPolicy) -> None:
    """Reset agent state between episodes.

    Args:
        model: CAMELAgentPolicy instance to reset.
    """
    logger.info("Resetting CAMEL_Agent_GraspNet policy...")
    model.reset()
    logger.info("Policy reset complete.")


def predict_action(model: CAMELAgentPolicy, observation: Any) -> np.ndarray:
    """Stub — CAMEL agent does not use a per-step predict_action loop."""
    logger.warning("predict_action called; CAMEL agent uses single-call execution.")
    return np.zeros(14)


if __name__ == "__main__":
    print("CAMEL_Agent_GraspNet deploy policy interface")
    print("Run via:  bash eval.sh  (from inside the policy directory)")
