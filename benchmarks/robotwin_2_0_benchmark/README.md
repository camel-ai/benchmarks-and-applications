# RoboTwin 2.0 Benchmark — CAMEL Agent for Dual-Arm Manipulation

This use case demonstrates a **training-free** robotic manipulation agent built with the
[CAMEL](https://github.com/camel-ai/camel) framework and evaluated on the
[RoboTwin 2.0](https://github.com/TeleAI-Infra/RoboTwin) benchmark.

A Vision-Language Model (VLM) is given a natural-language task description and autonomously
completes dual-arm manipulation by calling a custom toolkit that bridges the CAMEL agent to
the RoboTwin simulation environment.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  CAMEL ChatAgent (VLM)                  │
│         (gpt-4o or any OpenAI-compatible model)         │
└───────────────────┬─────────────────────────────────────┘
                    │ tool calls
┌───────────────────▼─────────────────────────────────────┐
│              RobotWinToolkit  (robotwin_toolkit.py)      │
│  Perception: observe_all / observe_robot_state           │
│              observe_and_grasp  (→ GraspNet service)     │
│  Grasping:   select_nearest_grasp / grasp_at_pose        │
│  Control:    move_delta / rotate_delta / control_gripper │
│              reset_home                                  │
└───────────────────┬─────────────────────────────────────┘
                    │ Python API
┌───────────────────▼─────────────────────────────────────┐
│           RoboTwin 2.0 Simulation Environment            │
└─────────────────────────────────────────────────────────┘
```

## Repository Layout

```
robotwin_2_0_benchmark/
├── policy/
│   └── CAMEL_Agent_GraspNet/          # Policy deployed into RoboTwin
│       ├── camel_agent_policy.py      # Core agent logic
│       ├── robotwin_toolkit.py        # CAMEL toolkit for RoboTwin
│       ├── colored_logger.py          # Colorized console logger
│       ├── deploy_policy.py           # RoboTwin deploy interface
│       ├── deploy_policy.yml          # Model & agent configuration
│       ├── eval.sh                    # Evaluation entry-point
│       └── graspnet_service/          # GraspNet FastAPI service
│           ├── graspnet_service.py    # FastAPI inference server
│           ├── database.py            # SQLAlchemy request tracker
│           ├── monitor.py             # Streamlit monitoring dashboard
│           └── test_client.py         # Smoke-test client
├── pyproject.toml
├── .env.example
└── README.md
```

## Installation

### Step 1 — Clone this repository

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set benchmarks/robotwin_2_0_benchmark
git checkout main
cd benchmarks/robotwin_2_0_benchmark
```

### Step 2 — Install RoboTwin 2.0

Follow the [official installation guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html).
Note the path where you cloned RoboTwin (referred to as `ROBOTWIN_PATH` below).

### Step 3 — Install graspnet-baseline

```bash
git clone https://github.com/graspnet/graspnet-baseline.git
```

Follow the [graspnet-baseline README](https://github.com/graspnet/graspnet-baseline#installation)
to install dependencies, compile the C++ operators, and install `graspnetAPI`.
Then download the pretrained checkpoint `checkpoint-rs.tar` as described there.

### Step 4 — Install Python dependencies

```bash
conda activate camel_robotwin
pip install 'camel-ai[all]'
pip install -e .
```

### Step 5 — Configure environment variables

```bash
cp .env.example .env
# Fill in OPENAI_API_KEY, OPENAI_API_BASE_URL, GRASPNET_BASELINE_PATH, GRASPNET_CHECKPOINT
```

### Step 6 — Install the policy into RoboTwin

```bash
cp -r policy/CAMEL_Agent_GraspNet /path/to/your/RoboTwin/policy/
cp .env /path/to/your/RoboTwin/policy/CAMEL_Agent_GraspNet/.env
```

### Step 7 — Start the GraspNet service

```bash
cd policy/CAMEL_Agent_GraspNet/graspnet_service
set -a && source ../.env && set +a
python graspnet_service.py
# Service listens at http://localhost:8000
```

Optionally launch the monitoring dashboard in another terminal:

```bash
cd policy/CAMEL_Agent_GraspNet/graspnet_service
set -a && source ../.env && set +a
streamlit run monitor.py
```

## Running Evaluation

```bash
cd /path/to/your/RoboTwin/policy/CAMEL_Agent_GraspNet
set -a && source .env && set +a
./eval.sh
```

Pass task arguments explicitly if needed:

```bash
./eval.sh pick_dual_bottles demo_clean 0 unseen
#          <task_name>       <config>   <gpu> <split>
```

Results are saved to `{ROBOTWIN_PATH}/eval_result/pick_dual_bottles/CAMEL_Agent_GraspNet/`.

## Configuration

Edit `policy/CAMEL_Agent_GraspNet/deploy_policy.yml` to change the model:

```yaml
model:
  type: 'gpt-4o'          # any OpenAI-compatible model ID
  CAMEL_MODEL_LOG_ENABLED: true
```

API credentials are read **only** from environment variables — never commit them to YAML:

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | API key for your LLM provider |
| `OPENAI_API_BASE_URL` | Base URL (default: `https://api.openai.com/v1`) |
| `GRASPNET_BASELINE_PATH` | Absolute path to your graspnet-baseline clone |
| `GRASPNET_CHECKPOINT` | Absolute path to `checkpoint-rs.tar` |
