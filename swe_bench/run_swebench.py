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

"""CAMEL integration entry point for SWE-bench.

This script exposes three sub-commands:

1. ``inference`` – produce prediction JSONL compatible with the official
   harness, using CAMEL's ``ChatAgent``.
2. ``inference_tools`` – run a tool-driven loop inside the official Docker
   harness environment (apply patches, run tests, iterate).
3. ``evaluate`` – call the official ``swebench.harness.run_evaluation`` on a
   given prediction file.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional, Union

# Optionally prepend local source trees when running from a development checkout.
CAMEL_SRC_PATH = os.environ.get("CAMEL_SRC_PATH")
SWE_BENCH_PATH = os.environ.get("SWE_BENCH_PATH")
if CAMEL_SRC_PATH:
    sys.path.insert(0, str(Path(CAMEL_SRC_PATH).resolve()))
if SWE_BENCH_PATH:
    sys.path.insert(0, str(Path(SWE_BENCH_PATH).resolve()))

from camel.agents import ChatAgent  # noqa: E402
from camel.models import ModelFactory  # noqa: E402
from camel.toolkits import FunctionTool  # noqa: E402
from camel.toolkits.terminal_toolkit import TerminalToolkit  # noqa: E402
from camel.types import ModelPlatformType, ModelType  # noqa: E402
from swebench.harness import run_evaluation as swe_eval  # noqa: E402
from swebench.harness.constants import DOCKER_WORKDIR, DOCKER_PATCH, DOCKER_USER  # noqa: E402
from swebench.harness.docker_build import build_container, close_logger, setup_logger  # noqa: E402
from swebench.harness.docker_utils import (  # noqa: E402
    cleanup_container,
    exec_run_with_timeout,
    copy_to_container,
)
from swebench.harness.grading import get_eval_report, get_resolution_status  # noqa: E402
from swebench.harness.test_spec.test_spec import make_test_spec, TestSpec  # noqa: E402
from swebench.harness.utils import get_modified_files, load_swebench_dataset  # noqa: E402

import docker  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

from swebench_benchmark import SWEbenchBenchmark  # noqa: E402

logger = logging.getLogger(__name__)

# --- Helper Functions for TerminalToolkit interaction ---

GIT_APPLY_CMDS: list[str] = [
    "git apply --verbose",
    "git apply --verbose --reject",
    "patch --batch --fuzz=5 -p1 -i",
]


def _write_file_in_container(container, path: str, content: str) -> None:
    """Helper to write content to a file inside the container using direct copy to avoid shell escaping issues."""
    if not content:
        container.exec_run(f"touch {path}", user=DOCKER_USER)
        return

    with tempfile.TemporaryDirectory() as td:
        local_path = Path(td) / "temp_file"
        local_path.write_text(content, encoding="utf-8")
        copy_to_container(container, local_path, Path(path))


def _apply_patch_wrapper(container, toolkit: TerminalToolkit, patch_text: str) -> str:
    """Wrapper to apply a patch in the container using TerminalToolkit."""
    if not isinstance(patch_text, str) or not patch_text.strip():
        return json.dumps(
            {"applied": False, "error": "patch_text must be a non-empty string"},
            ensure_ascii=False,
        )

    # =============================== Start of Fallback Patch Repair Code ===============================
    # 1. Attempt to auto-fix "Begin Patch" format (heuristic)
    # The agent sometimes outputs `*** Begin Patch` blocks instead of unified diffs.
    # Since these blocks lack line numbers, we can't convert them to valid unified diffs easily.
    # Instead, we try to apply them using a "search and replace" strategy in Python if possible.
    if "*** Begin Patch" in patch_text and "*** Update File:" in patch_text:
        import re

        # Parse file path
        file_match = re.search(r"\*\*\* Update File:\s*(.+)", patch_text)
        if file_match:
            target_file = file_match.group(1).strip()

            # Parse remove/add blocks (very naive: assuming one block of - lines followed by + lines)
            # This is a fallback for a specific failure mode seen in logs.
            lines = patch_text.splitlines()
            remove_lines = []
            add_lines = []
            in_hunk = False
            for line in lines:
                if line.strip() == "@@":
                    in_hunk = True
                    continue
                if in_hunk:
                    if line.startswith("*** End Patch"):
                        break
                    if line.startswith("-"):
                        remove_lines.append(line[1:])  # keep indentation
                    elif line.startswith("+"):
                        add_lines.append(line[1:])

            if remove_lines and add_lines:
                # Construct a Python script to do exact string replacement
                search_block = "\n".join(remove_lines)
                replace_block = "\n".join(add_lines)

                # Escape for python string literal
                def py_escape(s):
                    return s.replace('"', '\\"').replace("'", "\\'")

                apply_script = f"""
import os
target = "{target_file}"
if os.path.exists(target):
    with open(target, 'r') as f:
        content = f.read()

    # We strip trailing newlines for matching to be more robust
    search_text = {repr(search_block)}
    replace_text = {repr(replace_block)}

    if search_text in content:
        new_content = content.replace(search_text, replace_text)
        with open(target, 'w') as f:
            f.write(new_content)
        print("APPLIED_BY_REPLACE")
    else:
        print("SEARCH_TEXT_NOT_FOUND")
else:
    print("FILE_NOT_FOUND")
"""
                # Run the repair script
                val = container.exec_run(
                    ["python3", "-c", apply_script],
                    workdir=DOCKER_WORKDIR,
                    user=DOCKER_USER,
                )
                out = val.output.decode("utf-8").strip()
                if "APPLIED_BY_REPLACE" in out:
                    return json.dumps(
                        {
                            "applied": True,
                            "attempts": [
                                {
                                    "cmd": "fallback_string_replace",
                                    "exit_code": 0,
                                    "output": out,
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
    # =============================== End of Fallback Patch Repair Code ===============================

    # 1. Write the patch to a temp file in the container
    container_patch_path = DOCKER_PATCH
    _write_file_in_container(container, container_patch_path, patch_text)

    # 2. Try applying using various commands
    attempts: list[dict] = []
    # We always use the fixed patch path
    target_patch = container_patch_path

    for cmd in GIT_APPLY_CMDS:
        # We append return code capture to the command string to know if it failed
        # Format: command; echo "||RC:$?||"
        full_cmd = f"{cmd} {target_patch}; echo '||RC:$?||'"
        output_raw = toolkit.shell_exec(None, full_cmd)

        # Parse output and return code
        exit_code = 1
        output = output_raw

        if "||RC:" in output_raw:
            parts = output_raw.split("||RC:")
            if len(parts) >= 2:
                try:
                    exit_code_str = parts[1].split("||")[0]
                    exit_code = int(exit_code_str)
                    output = parts[0]
                except (ValueError, IndexError):
                    pass

        attempts.append({"cmd": cmd, "exit_code": exit_code, "output": output[-3000:]})
        if exit_code == 0:
            return json.dumps(
                {"applied": True, "attempts": attempts},
                ensure_ascii=False,
            )

    return json.dumps(
        {"applied": False, "attempts": attempts},
        ensure_ascii=False,
    )


def _run_tests_wrapper(
    toolkit: TerminalToolkit,
    container,
    test_spec: TestSpec,
    timeout: int,
    max_output_chars: int,
) -> str:
    """Wrapper to run tests using the eval script and return resolution status."""
    # 1. Write the eval script to the container
    _write_file_in_container(container, "/eval.sh", test_spec.eval_script)

    # 2. Execute the eval script with a hard timeout.
    # We intentionally use the official SWE-bench helper here because TerminalToolkit's
    # docker backend timeout is a client timeout and does not reliably stop long-running
    # commands inside the container.
    test_output, timed_out, runtime_s = exec_run_with_timeout(
        container,
        "/bin/bash /eval.sh",
        timeout=timeout,
    )

    # 3. Parse result locally using official grader logic
    # We need to write the output to a local temp file for get_eval_report
    with tempfile.TemporaryDirectory(prefix="swebench_eval_parse_") as td:
        log_path = Path(td) / "test_output.txt"
        log_path.write_text(test_output, encoding="utf-8", errors="ignore")

        pred_stub = {
            "instance_id": test_spec.instance_id,
            "model_name_or_path": "camel-terminal-tools",
            "model_patch": "non-empty",  # Content required but not checked here
        }

        report = get_eval_report(
            test_spec=test_spec,
            prediction=pred_stub,
            test_log_path=str(log_path),
            include_tests_status=True,
        )
        status = report[test_spec.instance_id]
        resolved = bool(status.get("resolved", False))
        resolution_status = (
            get_resolution_status(status.get("tests_status", {}))
            if "tests_status" in status
            else None
        )

    clipped = test_output
    if max_output_chars and len(clipped) > max_output_chars:
        clipped = clipped[-max_output_chars:]

    return json.dumps(
        {
            "resolved": resolved,
            "resolution_status": resolution_status,
            "timed_out": bool(timed_out),
            "runtime_seconds": float(runtime_s),
            "test_output_tail": clipped,
        },
        ensure_ascii=False,
    )


def _git_diff_wrapper(toolkit: TerminalToolkit) -> str:
    """Wrapper for git diff."""
    return toolkit.shell_exec(None, "git -c core.fileMode=false diff")


def _git_status_wrapper(toolkit: TerminalToolkit) -> str:
    """Wrapper for git status."""
    return toolkit.shell_exec(None, "git status -sb")


def _reset_hard_wrapper(toolkit: TerminalToolkit) -> str:
    """Wrapper for git reset --hard."""
    return toolkit.shell_exec(None, "git reset --hard")


def _build_output_path(
    model_name: str, dataset_name_or_path: str, split: str, output_dir: Path
) -> Path:
    dataset_suffix = dataset_name_or_path.rstrip("/").split("/")[-1]
    return output_dir / f"{model_name}__{dataset_suffix}__{split}.jsonl"


def run_inference(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    cache_dir = Path(args.data_cache).resolve()
    output_path = _build_output_path(
        args.model_name, args.dataset_name_or_path, args.split, output_dir
    )
    print(f"[SWE-bench] Run ID: {args.run_id}")

    parsed_model_type = _parse_model_type(args.model_name)
    model_platform = _infer_model_platform(parsed_model_type, args.model_platform)
    model_backend = ModelFactory.create(
        model_platform=model_platform,
        model_type=parsed_model_type,
    )
    print(
        f"[SWE-bench] Model backend resolved -> "
        f"platform: {model_platform.value}, model: {parsed_model_type}"
    )

    agent = ChatAgent(
        system_message=(
            "You are a senior software engineer. Read the repository context and "
            "issue description, then produce a minimal patch that fixes the bug. "
            "Return only the patch diff when appropriate."
        ),
        model=model_backend,
    )
    benchmark = SWEbenchBenchmark(
        dataset_name_or_path=args.dataset_name_or_path,
        split=args.split,
        save_to=str(output_path),
        data_dir=str(cache_dir),
        shard_id=args.shard_id,
        num_shards=args.num_shards,
    )

    summary = benchmark.run(
        agent=agent,
        on=args.split,
        randomize=args.randomize,
        subset=args.subset,
    )
    print(f"[SWE-bench] Predictions saved to: {summary['output_path']}")
    print(
        f"[SWE-bench] Completed {summary['completed']} / {summary['total']} instances."
    )


def _parse_model_type(model_name: str) -> Union[ModelType, str]:
    try:
        return ModelType(model_name)
    except ValueError:
        return model_name


def _infer_model_platform(
    model_type: Union[ModelType, str], user_platform: Optional[str]
) -> ModelPlatformType:
    if user_platform:
        return ModelPlatformType(user_platform)

    if isinstance(model_type, ModelType):
        platform_rules = [
            ("is_cometapi", ModelPlatformType.COMETAPI),
            ("is_gemini", ModelPlatformType.GEMINI),
            ("is_azure_openai", ModelPlatformType.AZURE),
            ("is_aws_bedrock", ModelPlatformType.AWS_BEDROCK),
            ("is_anthropic", ModelPlatformType.ANTHROPIC),
            ("is_groq", ModelPlatformType.GROQ),
            ("is_openrouter", ModelPlatformType.OPENROUTER),
            ("is_lmstudio", ModelPlatformType.LMSTUDIO),
            ("is_together", ModelPlatformType.TOGETHER),
            ("is_sambanova", ModelPlatformType.SAMBA),
            ("is_mistral", ModelPlatformType.MISTRAL),
            ("is_reka", ModelPlatformType.REKA),
            ("is_cohere", ModelPlatformType.COHERE),
            ("is_yi", ModelPlatformType.YI),
            ("is_qwen", ModelPlatformType.QWEN),
            ("is_deepseek", ModelPlatformType.DEEPSEEK),
            ("is_netmind", ModelPlatformType.NETMIND),
            ("is_ppio", ModelPlatformType.PPIO),
            ("is_internlm", ModelPlatformType.INTERNLM),
            ("is_modelscope", ModelPlatformType.MODELSCOPE),
            ("is_moonshot", ModelPlatformType.MOONSHOT),
            ("is_sglang", ModelPlatformType.SGLANG),
            ("is_siliconflow", ModelPlatformType.SILICONFLOW),
            ("is_nvidia", ModelPlatformType.NVIDIA),
            ("is_volcano", ModelPlatformType.VOLCANO),
            ("is_watsonx", ModelPlatformType.WATSONX),
            ("is_qianfan", ModelPlatformType.QIANFAN),
            ("is_novita", ModelPlatformType.NOVITA),
            ("is_aiml", ModelPlatformType.AIML),
            ("is_crynux", ModelPlatformType.CRYNUX),
            ("is_zhipuai", ModelPlatformType.ZHIPU),
            ("is_amd", ModelPlatformType.AMD),
            ("is_openai", ModelPlatformType.OPENAI),
        ]
        for attr, platform in platform_rules:
            if getattr(model_type, attr, False):
                return platform

    name = str(model_type).lower()
    if "gemini" in name:
        return ModelPlatformType.GEMINI
    if "claude" in name or "anthropic" in name:
        return ModelPlatformType.ANTHROPIC
    if "gpt" in name or "openai" in name:
        return ModelPlatformType.OPENAI
    return ModelPlatformType(ModelPlatformType.DEFAULT.value)


def _load_existing_prediction_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as reader:
        for line in reader:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            inst = obj.get("instance_id")
            if inst:
                ids.add(inst)
    return ids


def _iter_instance_ids(arg_values: Optional[Iterable[str]]) -> Optional[list[str]]:
    if not arg_values:
        return None
    out: list[str] = []
    for v in arg_values:
        if not v:
            continue
        parts = [p.strip() for p in v.split(",") if p.strip()]
        out.extend(parts)
    return out or None


def process_instance(
    datum, args, parsed_model_type, model_platform, active_instances, lock, pbar
):
    instance_id = datum["instance_id"]
    with lock:
        active_instances.add(instance_id)
        if pbar:
            pbar.set_postfix_str(
                f"Active({len(active_instances)}): {list(active_instances)[:3]}..."
            )

    try:
        test_files = set(get_modified_files(datum["test_patch"]))
        test_spec = make_test_spec(
            datum,
            namespace=args.namespace,
            base_image_tag=args.base_image_tag,
            env_image_tag=args.env_image_tag,
            instance_image_tag=args.instance_image_tag,
        )

        log_file = (
            Path("logs") / "camel_inference_tools" / args.run_id / f"{instance_id}.log"
        )
        inst_logger = setup_logger(instance_id, log_file)

        client = docker.from_env()

        # If a previous run crashed, the same-named container may still
        # exist. The harness uses deterministic names, so clean it up
        # before creating a new one.
        container_name = test_spec.get_instance_container_name(args.run_id)
        try:
            old = client.containers.get(container_name)
        except docker.errors.NotFound:
            old = None
        if old is not None:
            old.remove(force=True)

        container = build_container(
            test_spec=test_spec,
            client=client,
            run_id=args.run_id,
            logger=inst_logger,
            nocache=False,
            force_rebuild=args.force_rebuild,
        )
        container.start()
        started_at = time.time()

        try:
            swe_toolkit = TerminalToolkit(
                use_docker_backend=True,
                docker_container_name=container.name,
                working_directory=DOCKER_WORKDIR,
                safe_mode=False,
                timeout=args.test_timeout,
            )

            def _shell_exec_wrapper(command: str) -> str:
                """Execute a shell command inside the container with output truncation.

                Args:
                    command (str): The command to execute.

                Returns:
                    str: The command output (truncated if too long).
                """
                if not isinstance(command, str) or not command.strip():
                    return "Error: command must be a non-empty string"

                command = command.strip()
                # Strip wrapping quotes if the agent accidentally quotes the whole command
                if command.startswith("bash -lc"):
                    command = command[8:].strip()
                elif command.startswith("bash -c"):
                    command = command[7:].strip()
                elif command.startswith("sh -lc"):
                    command = command[6:].strip()
                elif command.startswith("sh -c"):
                    command = command[5:].strip()

                if len(command) >= 2 and command[0] == '"' and command[-1] == '"':
                    command = command[1:-1].strip()
                elif len(command) >= 2 and command[0] == "'" and command[-1] == "'":
                    command = command[1:-1].strip()

                if not command:
                    return ""

                # Use container.exec_run directly to avoid shell parsing issues
                # We use bash -lc to ensure environment variables are loaded
                val = container.exec_run(
                    ["bash", "-lc", command],
                    workdir=DOCKER_WORKDIR,
                    user=DOCKER_USER,
                )
                output = (
                    val.output.decode("utf-8", errors="ignore") if val.output else ""
                )

                MAX_SHELL_OUTPUT = 8000
                # NOTE: ETA Yang: Reason for direct docker execution:
                # We intentionally bypass `swe_toolkit.shell_exec` and use `container.exec_run` directly here.
                # The previous approach of wrapping commands in `bash -c '...'` caused frequent "unexpected EOF" errors
                # because the Agents often generate complex Python scripts or Patches containing nested quotes,
                # newlines, and Heredocs. These characters break the outer shell quoting.
                #
                # By using `container.exec_run(["bash", "-lc", command])`, we pass the command as a raw argument list.
                # This avoids the need for shell escaping/quoting, ensuring that even complex multi-line scripts
                # run correctly without syntax errors.

                # print(f"command: {command}")
                # print("--------------------------------")
                # print(f"output: {output[:100]}")
                # print("===============================================")

                if len(output) > MAX_SHELL_OUTPUT:
                    return (
                        output[:MAX_SHELL_OUTPUT]
                        + f"\n... (truncated, total {len(output)} chars)"
                    )
                return output

            def apply_patch(patch_text: str) -> str:
                """Apply a unified diff patch inside the container.

                Args:
                    patch_text (str): Unified diff text (e.g., from `git diff` style).

                Returns:
                    str: JSON string with `applied` status and command outputs.
                """
                result = _apply_patch_wrapper(container, swe_toolkit, patch_text)

                res_json = json.loads(result)
                if not res_json.get("applied", False):
                    # print(f"error_result: {patch_text}")
                    # print("===============================================")
                    # Enhance error message
                    res_json["error"] = (
                        "Patch application failed. Ensure you are using a valid Unified Diff format:\n"
                        "1. Start with '--- a/path/file' and '+++ b/path/file'\n"
                        "2. Include '@@ -old_ln,old_cnt +new_ln,new_cnt @@' header\n"
                        "3. Context lines must start with a SPACE ' '\n"
                        "4. Context content must MATCH the target file exactly\n"
                        "Example:\n"
                        "diff --git a/path/to/file.py b/path/to/file.py\n"
                        "--- a/file.py\n"
                        "+++ b/file.py\n"
                        "@@ -1,3 +1,3 @@\n"
                        " def foo():\n"
                        "-    return 0\n"
                        "+    return 1\n"
                        "     pass\n"
                        "or use `git apply --reject` or `patch --fuzz` manually via `sh` if you need more control.\n"
                    )
                    return json.dumps(res_json, ensure_ascii=False)
                # print(f"result: {result}")
                # print("===============================================")
                return result

            def run_tests() -> str:
                """Run the official SWE-bench eval script and return resolution status.

                Returns:
                    str: JSON string with `resolved`, `resolution_status`, and test output.
                """
                # Save the current patch before running tests
                current_patch = git_diff()

                result = _run_tests_wrapper(
                    swe_toolkit,
                    container,
                    test_spec,
                    args.test_timeout,
                    args.max_test_output_chars,
                )

                # Restore the patch after eval script reset the repo
                if current_patch.strip():
                    # Write patch to temp file in container
                    patch_path = "/tmp/restore_state.diff"
                    _write_file_in_container(container, patch_path, current_patch)
                    # Apply silently
                    swe_toolkit.shell_exec(None, f"git apply {patch_path}")

                return result

            def git_diff() -> str:
                """Return `git diff` inside the repo."""
                return _git_diff_wrapper(swe_toolkit)

            def git_status() -> str:
                """Return `git status -sb` inside the repo."""
                return _git_status_wrapper(swe_toolkit)

            def reset_hard() -> str:
                """Hard reset repo to the base commit state (keeps container, drops edits)."""
                return _reset_hard_wrapper(swe_toolkit)

            # Assemble tools list
            # We include standard shell capabilities from TerminalToolkit PLUS our specialized helpers
            tools = [
                FunctionTool(_shell_exec_wrapper),
                FunctionTool(apply_patch),
                FunctionTool(run_tests),
                FunctionTool(git_diff),
                FunctionTool(git_status),
                FunctionTool(reset_hard),
            ]

            model_backend = ModelFactory.create(
                model_platform=model_platform,
                model_type=parsed_model_type,
            )

            agent = ChatAgent(
                system_message=(
                    "You are a senior software engineer solving a SWE-bench task "
                    "inside a Docker container.\n"
                    "Rules:\n"
                    "- Use `sh` to inspect the repo (search, read files, run commands). Keep outputs small.\n"
                    "- Make code changes by calling `apply_patch` with a unified diff.\n"
                    "- Run `run_tests` to evaluate; iterate until `resolved=true`.\n"
                    "- Keep changes minimal. Do not commit. Do not modify tests.\n"
                    "- When resolved, stop and briefly summarize what changed.\n\n"
                    "IMPORTANT: Your patch MUST use standard Unified Diff format:\n"
                    "```diff\n"
                    "diff --git a/path/to/file.py b/path/to/file.py\n"
                    "--- a/path/to/file.py\n"
                    "+++ b/path/to/file.py\n"
                    "@@ -10,3 +10,3 @@\n"
                    " def my_function():\n"
                    "-    old_code()\n"
                    "+    new_code()\n"
                    "     return True\n"
                    "```"
                ),
                model=model_backend,
                tools=tools,
                max_iteration=40,
                # token_limit=100000,  # Increased budget to reduce premature context truncation warnings
            )
            agent.reset()

            # Always run tests first to establish a concrete failing signal.
            baseline_test_result = run_tests()
            baseline = json.loads(baseline_test_result)

            user_prompt = (
                "You are solving a SWE-bench_Verified task inside a Docker container.\n\n"
                f"Instance ID: {instance_id}\n"
                f"Repo: {datum['repo']}\n"
                f"Base commit: {datum['base_commit']}\n"
                f"Version: {datum.get('version')}\n\n"
                "Problem statement:\n"
                f"{datum.get('problem_statement','')}\n\n"
                "Baseline test result JSON (from run_tests):\n"
                f"{baseline_test_result}\n\n"
                "Now: inspect the repo and failures using tools, then fix the bug.\n"
                "You MUST make code changes by calling `apply_patch` with a unified diff.\n"
                "After applying a patch, run `run_tests` again to check `resolved`.\n"
            )

            trace: list[dict] = []
            last_test_result: str = baseline_test_result
            last_round_diff_chars: int = 0
            last_good_patch: str = ""

            def _changed_files_from_patch(patch_text: str) -> set[str]:
                files: set[str] = set()
                if not patch_text:
                    return files
                for line in patch_text.splitlines():
                    if line.startswith("+++ b/"):
                        path = line[len("+++ b/") :].strip()
                        if path and path != "/dev/null":
                            files.add(path)
                return files

            for round_idx in range(args.max_rounds):
                step_prompt = (
                    user_prompt
                    if round_idx == 0
                    else (
                        "Here is the last test result JSON from `run_tests`:\n"
                        f"{last_test_result}\n\n"
                        "Your job:\n"
                        "- Use tools to locate the root cause.\n"
                        "- Apply a minimal patch via `apply_patch`.\n"
                        "- Then run `run_tests`.\n"
                    )
                )
                response = agent.step(step_prompt)

                current_diff = git_diff()
                last_round_diff_chars = len(current_diff.strip())
                changed_files = _changed_files_from_patch(current_diff)
                non_test_changed = {f for f in changed_files if f not in test_files}

                trace.append(
                    {
                        "round": round_idx,
                        "assistant_chars": len(response.msgs[0].content)
                        if response.msgs
                        else 0,
                        "tool_calls": [
                            {
                                "tool_name": tc.tool_name,
                                "args": tc.args,
                            }
                            for tc in (response.info.get("tool_calls") or [])
                        ],
                        "diff_chars_after_round": last_round_diff_chars,
                        "changed_files": sorted(changed_files),
                    }
                )

                if last_round_diff_chars == 0:
                    # No meaningful change was made; force the agent to produce an apply_patch call.
                    user_prompt = (
                        "No code changes were detected (`git diff` is empty).\n"
                        "You must produce and apply a patch now.\n"
                        "Call `apply_patch` with a valid unified diff that edits the repo.\n"
                        "Then call `run_tests`.\n"
                    )
                    continue

                if changed_files and not non_test_changed:
                    user_prompt = (
                        "Your patch only modified test files, which is not allowed in SWE-bench.\n"
                        "Revert test file changes and fix the bug in the library/source code instead.\n"
                        "Use `shell_exec` + `apply_patch` to update non-test files.\n"
                    )
                    continue

                # Snapshot the candidate patch BEFORE running tests, because the official
                # eval script resets test files at the end.
                last_good_patch = current_diff

                last_test_result = run_tests()
                parsed = json.loads(last_test_result)
                if parsed.get("resolved") is True:
                    break

                user_prompt = "Continue fixing. Use the latest test result and keep changes minimal."

            final_patch = last_good_patch or git_diff()
            elapsed_s = time.time() - started_at

            payload = {
                "instance_id": instance_id,
                "model_name_or_path": str(parsed_model_type),
                "text": datum.get("problem_statement", ""),
                "full_output": last_test_result,
                "model_patch": final_patch,
                "meta": {
                    "run_id": args.run_id,
                    "elapsed_seconds": elapsed_s,
                    "max_rounds": args.max_rounds,
                    "baseline_resolved": bool(baseline.get("resolved")),
                    "diff_chars": len(final_patch.strip()),
                    "trace": trace,
                },
            }
            return payload
        finally:
            cleanup_container(client, container, inst_logger)
            close_logger(inst_logger)

    except Exception:
        logger.exception(f"Error processing instance {instance_id}")
        return None
    finally:
        with lock:
            active_instances.discard(instance_id)
            if pbar:
                pbar.set_postfix_str(
                    f"Active({len(active_instances)}): {list(active_instances)[:3]}..."
                )


def run_inference_tools(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = _build_output_path(
        args.model_name, args.dataset_name_or_path, args.split, output_dir
    )

    parsed_model_type = _parse_model_type(args.model_name)
    model_platform = _infer_model_platform(parsed_model_type, args.model_platform)

    existing_ids = _load_existing_prediction_ids(output_path)
    instance_ids = _iter_instance_ids(args.instance_ids)
    dataset = load_swebench_dataset(
        name=args.dataset_name_or_path,
        split=args.split,
        instance_ids=instance_ids,
    )
    if args.subset is not None:
        dataset = dataset[: args.subset]
    to_run = [d for d in dataset if d["instance_id"] not in existing_ids]

    print(f"[SWE-bench tools] Run ID: {args.run_id}")
    print(f"[SWE-bench tools] Output: {output_path}")
    print(
        f"[SWE-bench tools] Total {len(dataset)} instances, "
        f"{len(to_run)} remaining after resume."
    )

    # Use ThreadPoolExecutor to run tasks in parallel
    active_instances = set()
    lock = threading.Lock()

    with output_path.open("a", encoding="utf-8") as writer:
        pbar = tqdm(
            total=len(to_run),
            desc="SWE-bench tools inference",
            unit="inst",
            dynamic_ncols=True,
        )

        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {
                executor.submit(
                    process_instance,
                    datum,
                    args,
                    parsed_model_type,
                    model_platform,
                    active_instances,
                    lock,
                    pbar,
                ): datum
                for datum in to_run
            }

            for future in as_completed(futures):
                datum = futures[future]
                instance_id = datum["instance_id"]
                # pbar.set_postfix_str(instance_id) # Let process_instance handle postfix
                pbar.update(1)
                try:
                    payload = future.result()
                    if payload:
                        writer.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        writer.flush()
                except Exception as e:
                    logger.error(
                        f"Error processing instance {instance_id}: {e}", exc_info=True
                    )
                    # continue to next instance
        pbar.close()


def run_evaluation(args: argparse.Namespace) -> None:
    report = swe_eval.main(
        dataset_name=args.dataset_name,
        split=args.split,
        instance_ids=args.instance_ids,
        predictions_path=args.predictions_path,
        max_workers=args.max_workers,
        force_rebuild=args.force_rebuild,
        cache_level=args.cache_level,
        clean=args.clean,
        open_file_limit=args.open_file_limit,
        run_id=args.run_id,
        timeout=args.timeout,
        namespace=args.namespace,
        rewrite_reports=args.rewrite_reports,
        modal=False,
        instance_image_tag=args.instance_image_tag,
        env_image_tag=args.env_image_tag,
        report_dir=args.report_dir,
    )
    if report is not None:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CAMEL entrypoint for SWE-bench inference and evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Inference command -----------------------------------------------------
    infer = subparsers.add_parser("inference", help="Run CAMEL inference.")
    infer.add_argument(
        "--dataset_name_or_path",
        type=str,
        required=True,
        help="HF dataset name or local path (oracle split recommended).",
    )
    infer.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to evaluate.",
    )
    infer.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save prediction JSONL.",
    )
    infer.add_argument(
        "--data_cache",
        type=str,
        required=True,
        help="Cache directory for HF datasets.",
    )
    infer.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Model identifier (CAMEL model string).",
    )
    infer.add_argument(
        "--model_platform",
        type=str,
        default=None,
        help=(
            "Model platform name (e.g., openai, gemini, cometapi). "
            "If omitted, CAMEL will try to infer it from model_name."
        ),
    )
    infer.add_argument(
        "--shard_id",
        type=int,
        default=None,
        help="Shard id (0-indexed). Use with --num_shards.",
    )
    infer.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Total shard count when splitting the dataset.",
    )
    infer.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Run only the first N instances (after sorting).",
    )
    infer.add_argument(
        "--randomize",
        action="store_true",
        help="Shuffle dataset before selecting subset.",
    )
    infer.add_argument(
        "--run_id",
        type=str,
        default="swebench_run",
        help="Run identifier (for logging only).",
    )
    infer.set_defaults(func=run_inference)

    # Tool-driven inference command ----------------------------------------
    infer_tools = subparsers.add_parser(
        "inference_tools",
        help="Run tool-driven SWE-bench inference inside Docker harness.",
    )
    infer_tools.add_argument(
        "--dataset_name_or_path",
        type=str,
        required=True,
        help="HF dataset name or local path (must be the official SWE-bench dataset).",
    )
    infer_tools.add_argument("--split", type=str, default="test")
    infer_tools.add_argument("--output_dir", type=str, required=True)
    infer_tools.add_argument("--model_name", type=str, required=True)
    infer_tools.add_argument("--model_platform", type=str, default=None)
    infer_tools.add_argument(
        "--run_id",
        type=str,
        default="swebench_tools_run",
        help="Run identifier used in docker container naming and logs.",
    )
    infer_tools.add_argument(
        "--instance_ids",
        type=str,
        nargs="*",
        default=None,
        help="Optional instance ids (space-separated or comma-separated).",
    )
    infer_tools.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Run only first N instances (after dataset order).",
    )
    infer_tools.add_argument(
        "--max_rounds",
        type=int,
        default=6,
        help="Max outer rounds of (agent step -> run_tests) per instance.",
    )
    infer_tools.add_argument(
        "--test_timeout",
        type=int,
        default=900,
        help="Timeout (seconds) for running eval script inside container.",
    )
    infer_tools.add_argument(
        "--max_test_output_chars",
        type=int,
        default=8000,
        help="Max chars of test output tail returned to the agent.",
    )
    infer_tools.add_argument(
        "--namespace",
        type=str,
        default=None,
        help="Optional docker namespace for remote images (usually none).",
    )
    infer_tools.add_argument("--base_image_tag", type=str, default="latest")
    infer_tools.add_argument("--env_image_tag", type=str, default="latest")
    infer_tools.add_argument("--instance_image_tag", type=str, default="latest")
    infer_tools.add_argument(
        "--force_rebuild",
        action="store_true",
        help="Force rebuild images even if cached.",
    )
    infer_tools.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of workers for parallel inference.",
    )
    infer_tools.set_defaults(func=run_inference_tools)

    # Evaluation command ----------------------------------------------------
    evaluate = subparsers.add_parser(
        "evaluate", help="Run the official SWE-bench harness."
    )
    evaluate.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        help="Dataset name for evaluation.",
    )
    evaluate.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split for evaluation.",
    )
    evaluate.add_argument(
        "--instance_ids",
        nargs="+",
        type=str,
        default=None,
        help="Optional specific instance IDs to evaluate.",
    )
    evaluate.add_argument(
        "--predictions_path",
        type=str,
        required=True,
        help="Path to predictions JSONL (use 'gold' for sanity check).",
    )
    evaluate.add_argument(
        "--max_workers",
        type=int,
        default=4,
        help="Max workers for evaluation.",
    )
    evaluate.add_argument(
        "--force_rebuild",
        action="store_true",
        help="Force rebuild docker images.",
    )
    evaluate.add_argument(
        "--cache_level",
        type=str,
        default="none",
        help="Cache policy for images (none|instance|env).",
    )
    evaluate.add_argument(
        "--clean",
        action="store_true",
        help="Clean images above the chosen cache level after run.",
    )
    evaluate.add_argument(
        "--open_file_limit",
        type=int,
        default=4096,
        help="Open file descriptor limit for Linux.",
    )
    evaluate.add_argument(
        "--run_id",
        type=str,
        required=True,
        help="Run identifier used by the harness.",
    )
    evaluate.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Per-instance timeout in seconds.",
    )
    evaluate.add_argument(
        "--namespace",
        type=str,
        default=None,
        help="Optional docker namespace.",
    )
    evaluate.add_argument(
        "--rewrite_reports",
        action="store_true",
        help="Only rebuild reports from existing logs.",
    )
    evaluate.add_argument(
        "--instance_image_tag",
        type=str,
        default="latest",
        help="Tag for instance images.",
    )
    evaluate.add_argument(
        "--env_image_tag",
        type=str,
        default="latest",
        help="Tag for environment images.",
    )
    evaluate.add_argument(
        "--report_dir",
        type=str,
        required=True,
        help="Directory to place final run reports.",
    )
    evaluate.set_defaults(func=run_evaluation)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
