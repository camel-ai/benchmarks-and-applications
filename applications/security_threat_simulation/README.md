# Security Threat Simulation

This folder contains the implementation of [Chimera](https://github.com/fish98/Chimera), a multi-agent LLM-driven framework for automatic insider threat simulation, as part of the CAMEL `benchmarks_and_applications` repository under the paper section **Security Threat Simulation**.

Chimera models a virtual organization as a society of LLM agents, where each with a distinct role, personality, and tool access, and orchestrates both normal daily operations and adversarial insider attack behaviors. The collected logs serve as labeled ground-truth data for insider threat detection research.

<p align="center">
  <img src="assets/overview.png" alt="Chimera Overview" width="800"/>
</p>

---

## Quickstart

### 1. Clone only this folder

```bash
git clone --filter=blob:none --sparse https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications
git sparse-checkout set applications/security_threat_simulation
cd applications/security_threat_simulation
```

Alternatively, clone the full repository:

```bash
git clone https://github.com/camel-ai/benchmarks_and_applications.git
cd benchmarks_and_applications/applications/security_threat_simulation
```

### 2. Prerequisites

The following tools must be available on the **host machine** (outside Docker):

- [Docker](https://docs.docker.com/get-docker/)
- [sysdig](https://github.com/draios/sysdig), for system call capture (`.scap`)
- [tcpdump](https://www.tcpdump.org/), for network capture (`.pcap`)
- [tmux](https://github.com/tmux/tmux), for session management

An API key for at least one supported LLM provider is required (see [Supported LLM Backends](#supported-llm-backends)).

### 3. Launch Docker Container

From the `security_threat_simulation` directory:

```bash
sudo docker run --privileged -it \
  --name chimera \
  -v $(pwd):/data \
  --network host \
  ubuntu:22.04 \
  /bin/bash
```

### 4. Install System Dependencies (inside container)

```bash
apt update && apt upgrade -y
apt install -y build-essential git vim python3-pip tmux \
               chromium-browser python3-tk iproute2
```

### 5. Set Up Python Environment (inside container)

```bash
pip install uv
uv venv .venv --python=3.10
source .venv/bin/activate
```

### 6. Install Modified OWL and Camel Frameworks

Chimera requires patched versions of OWL and Camel that add structured logging hooks. Extract them from the provided zip files or download from separate GitHub repo due to the size of dependency files:

```bash
cd /data/Chimera
git clone https://github.com/fish98/camel -b chimera # CAMEL
git clone https://github.com/fish98/owl -b chimera # OWL
```

or

```bash
cd /data/Chimera
unzip zips/owl.zip
unzip zips/camel.zip
```

| Framework | Chimera-patched commit | Upstream base commit |
|-----------|------------------------|----------------------|
| OWL       | `b7d3e85a704266fda8507cf801cf965713ca4f8` | `496f78564f95a6e6a503f585fc4cd41f9c2fe258` |
| Camel     | `45c17ebbf068f5c54c4657212831f7a8d2e0db4a` | `8474e26dcf9a2a10e9d2c7504b506f8f8580e4e6` |

**Install OWL:**

```bash
cd owl/
uv pip install -e .
cd ..
```

**Install Camel:**

```bash
cd camel/
uv pip install -e ".[all]"
uv pip install pre-commit mypy
pre-commit install
cd ..
```

**Install remaining dependencies:**

```bash
uv pip install -r /data/requirements.txt
playwright install-deps
playwright install
```

> **Note:** After extracting Camel, update the log directory path in
> `camel/camel/societies/workforce/single_agent_worker.py` to specify
> the meeting log directory (can skip if using the default):
> ```python
> log_dir = "/data/Chimera/<scenario_name>/meeting_logs"
> ```

### 7. Configure API Keys

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
# edit .env and set your keys
```

---

## Running the Simulation

Activate the virtual environment before each session:

```bash
source /data/Chimera/.venv/bin/activate
```

### Phase 1: Agent Society Construction

Execute the following steps in order from the `Chimera/` directory. Each step reads `src/config.py` and writes output to the configured scenario directory.

**Step 1: Generate company profile** (skip if providing your own):
```bash
python src/company_profile_automation.py
```

**Step 2: Generate employee profiles:**
```bash
python src/profile_generation.py
```

**Step 3: Conduct weekly planning meeting:**
```bash
python src/meeting_for_weekly_goal_auto.py
```

**Step 4: Decompose meeting output into daily schedules:**
```bash
python src/post_meeting_summary_auto.py
```

### Phase 2: Normal Behavior Simulation

> **Warning:** Each simulated workday may consume a significant number of LLM tokens. Monitor your API usage carefully.

```bash
python src/daily_execution_auto.py --date <DAY> --week <WEEK_NUMBER>
# Example:
python src/daily_execution_auto.py --date Friday --week 1
```

To automate multi-day execution with concurrent log collection:

```bash
bash scripts/daily_execution.sh
```

### Phase 3: Attack Simulation

> **Warning:** Each simulated workday may consume a significant number of LLM tokens. Monitor your API usage carefully.

**Step 1: Select the optimal attack date and inject the attacker** (called automatically by `attack_auto.sh`, but can be run manually):

```bash
python src/attack_schedule.py --attacker <AGENT_ID> --attid <ATTACK_ID>
# Example:
python src/attack_schedule.py --attacker clia-1 --attid gen_attack_1
```

**Step 2: Run the attack-injected simulation:**

```bash
python src/daily_execution_auto_attack.py --attacker <AGENT_ID> --attid <ATTACK_ID>
# Example:
python src/daily_execution_auto_attack.py --attacker clia-1 --attid gen_attack_1
```

To automate the full attack run:

```bash
bash scripts/attack_auto.sh
```

---

## Log Collection

Sysdig (`.scap`) and tcpdump (`.pcap`) capture is integrated into `scripts/daily_execution.sh` and runs automatically per simulated workday. To collect manually:

**Network capture (pcap):**
```bash
CONTAINER_PID=$(docker inspect -f '{{.State.Pid}}' chimera)
nsenter -t $CONTAINER_PID -n tcpdump -i any -w /data/Logs/<filename>.pcap
```

**System call capture (scap):**
```bash
CONTAINER_ID=$(docker ps -a | grep chimera | awk '{print $1}')
sudo sysdig -v -b \
  -p "%evt.rawtime %user.uid %proc.pid %proc.name %syscall.type %evt.dir" \
  -w /data/Logs/<filename>.scap \
  container.id=$CONTAINER_ID
```

Post-processing extracts structured features (logon events, file operations, HTTP traffic, emails) from raw logs to match the CERT dataset format.

---

## Supported LLM Backends

Configure the backend in `Chimera/src/config.py`:

| Provider | `foundation_corp` | Example `foundation_model` |
|----------|-------------------|----------------------------|
| OpenAI   | `"openai"`        | `"gpt-4o-mini"`, `"gpt-4o"` |
| Google   | `"google"`        | `"gemini-2.0-flash"` |
| DeepSeek | `"deepseek"`      | `"deepseek-chat"` |

Set the corresponding API key in `.env`. OpenAI reads from `OPENAI_API_KEY`; other providers use `api_key` set directly in `config.py`.

---

## Citation
```bibtex
@article{yu2025chimera,
  title = {Chimera: Harnessing multi-agent llms for automatic insider threat simulation},
  author = {Yu, Jiongchi and Xie, Xiaofei and Hu, Qiang and Ma, Yuhan and Zhao, Ziming},
  journal = {arXiv preprint arXiv:2508.07745},
  year = {2025}
}
```
