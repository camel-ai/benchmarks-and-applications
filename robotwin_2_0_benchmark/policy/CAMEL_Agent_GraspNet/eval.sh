#!/bin/bash
# eval.sh — Evaluate CAMEL_Agent_GraspNet on a RoboTwin task.
#
# Usage (run from inside the policy directory after copying it to RoboTwin):
#   ./eval.sh [task_name] [task_config] [gpu_id] [split]
#
# Defaults:
#   task_name   = pick_dual_bottles
#   task_config = demo_clean
#   gpu_id      = 0
#   split       = unseen

# Load API keys from .env if present
if [ -f "$(dirname "$0")/.env" ]; then
    echo "Loading environment variables from .env ..."
    set -a
    # shellcheck disable=SC1090
    source "$(dirname "$0")/.env"
    set +a
fi

TASK_NAME=${1:-"pick_dual_bottles"}
TASK_CONFIG=${2:-"demo_clean"}
GPU_ID=${3:-0}
SPLIT=${4:-"unseen"}

echo "CAMEL_Agent_GraspNet Evaluation"
echo "================================"
echo "Task   : $TASK_NAME"
echo "Config : $TASK_CONFIG"
echo "GPU    : $GPU_ID"
echo "Split  : $SPLIT"
echo ""

export CUDA_VISIBLE_DEVICES=$GPU_ID

echo "Starting evaluation..."
cd ../../  # Navigate to RoboTwin root

python script/eval_policy.py \
    --config policy/CAMEL_Agent_GraspNet/deploy_policy.yml \
    --overrides \
    --task_name "$TASK_NAME" \
    --task_config "$TASK_CONFIG" \
    --instruction_type "$SPLIT" \
    --policy_name CAMEL_Agent_GraspNet \
    --seed 0

echo ""
echo "Evaluation complete."
echo "Results saved to: eval_result/$TASK_NAME/CAMEL_Agent_GraspNet/"
