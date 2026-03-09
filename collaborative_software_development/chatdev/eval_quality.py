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
import argparse
import os
import re
import sys
import subprocess
import time
import numpy as np
from openai import OpenAI

_OPENAI_CLIENT = None


def get_openai_client():
    global _OPENAI_CLIENT
    if _OPENAI_CLIENT is not None:
        return _OPENAI_CLIENT

    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_API_BASE_URL") or os.environ.get("BASE_URL")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is required.")

    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    _OPENAI_CLIENT = OpenAI(**kwargs)
    return _OPENAI_CLIENT


def getFilesFromType(sourceDir, filetype):
    files = []
    for root, directories, filenames in os.walk(sourceDir):
        for filename in filenames:
            if filename.endswith(filetype):
                files.append(os.path.join(root, filename))
    return files


def get_code(directory):
    def _format_code(code):
        code = "\n".join([line for line in code.split("\n") if len(line.strip()) > 0])
        return code

    codebooks = {}
    filepaths = getFilesFromType(directory, ".py")
    for filepath in filepaths:
        filename = os.path.basename(filepath)
        codebooks[filename] = _format_code(open(filepath, "r", encoding="utf-8").read())

    code = ""
    for filename in codebooks.keys():
        code += "{}\n```Python\n{}\n```\n\n".format(filename, codebooks[filename])

    if len(code) == 0:
        code = "# None"

    return code.strip()


def get_completeness(directory):
    assert os.path.isdir(directory)
    vn = get_code(directory)
    lines = vn.split("\n")
    lines = [
        line
        for line in lines
        if "password" not in line.lower()
        and "passenger" not in line.lower()
        and "passed" not in line.lower()
        and "passes" not in line.lower()
    ]
    lines = [line for line in lines if "pass" in line.lower() or "todo" in line.lower()]
    if len(lines) > 0:
        return 0.0
    return 1.0


def get_executability(directory, warmup_seconds=5, kill_grace=3):
    assert os.path.isdir(directory)

    # 1) 找入口 main.py
    entry_path = None
    for root, _, files in os.walk(directory):
        if "main.py" in files:
            entry_path = os.path.join(root, "main.py")
            break
    if entry_path is None:
        return 0.0

    run_dir = os.path.dirname(entry_path)

    # 2) 用当前解释器，且通过环境变量尽量禁用 reloader（不能改用户代码时尽力而为）
    py = sys.executable
    cmd = [py, os.path.basename(entry_path)]
    env = os.environ.copy()
    env.setdefault("FLASK_DEBUG", "0")
    env.setdefault("FLASK_ENV", "production")
    # 这个能绕过一层 reloader 的父进程逻辑（很多情况下有效）
    env.setdefault("WERKZEUG_RUN_MAIN", "true")
    env.setdefault("PYTHONUNBUFFERED", "1")  # 行缓冲打印更及时

    # 3) 启动（Windows：开新进程组，便于 taskkill /T）
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(
        cmd,
        cwd=run_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        creationflags=creationflags,
    )

    # 4) 预热：给它启动时间；若期间崩溃就按退出码/错误判定
    start = time.time()
    while time.time() - start < warmup_seconds:
        rc = proc.poll()
        if rc is not None:
            # 预热内提前退出：rc==0 通过；非0 失败（额外看 Traceback）
            try:
                out, err = proc.communicate(timeout=kill_grace)
            except subprocess.TimeoutExpired:
                out, err = "", ""
            if rc == 0:
                return 1.0
            if re.search(
                r"Traceback \(most recent call last\):", (err or ""), re.I
            ) or re.search(r"\b\w+Error:", (err or "")):
                return 0.0
            return 0.0
        time.sleep(0.15)

    # 5) 到这步说明“活过了预热窗口”，视为成功启动 → 主动杀进程树
    subprocess.run(
        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=3,
    )

    # 6) 给个宽限，收尾读取（如果子进程还占管道，避免死等）
    try:
        out, err = proc.communicate(timeout=kill_grace)
    except subprocess.TimeoutExpired:
        # 不再继续等：关闭管道并返回（避免挂死）
        try:
            proc.stdout.close()
        except Exception:
            pass
        try:
            proc.stderr.close()
        except Exception:
            pass
        err = ""

    # 7) 最终判定：只要没有致命回溯，视为通过
    if re.search(
        r"Traceback \(most recent call last\):", (err or ""), re.I
    ) or re.search(r"\b\w+Error:", (err or "")):
        return 0.0
    return 1.0


def get_consistency(directory):
    def remove_comments(string):
        def remove_comments_by_regex(string, regex):
            lines = string.split("\n")
            lines = [line for line in lines if not line.strip().startswith("#")]
            string = "\n".join(lines)
            comments = []
            matches = re.finditer(regex, string, re.DOTALL)
            for match in matches:
                group1 = match.group(1)
                comments.append(group1)
            for comment in comments + ["''''''\n"]:
                string = string.replace(comment, "")
            return string

        string = remove_comments_by_regex(string, r"'''(.*?)'''")
        string = remove_comments_by_regex(string, r"\"\"\"(.*?)\"\"\"")
        return string

    def get_text_embedding(text: str):
        if text == "":
            text = "None"
        client = get_openai_client()
        ada_embedding = client.embeddings.create(
            input=text, model="text-embedding-ada-002"
        ).model_dump()["data"][0]["embedding"]
        return ada_embedding

    def get_code_embedding(code: str):
        if code == "":
            code = "#"
        client = get_openai_client()
        ada_embedding = client.embeddings.create(
            input=code, model="text-embedding-ada-002"
        ).model_dump()["data"][0]["embedding"]
        return ada_embedding

    def get_cosine_similarity(embeddingi, embeddingj):
        embeddingi = np.array(embeddingi)
        embeddingj = np.array(embeddingj)
        cos_sim = embeddingi.dot(embeddingj) / (
            np.linalg.norm(embeddingi) * np.linalg.norm(embeddingj)
        )
        return cos_sim

    assert os.path.isdir(directory)
    files = getFilesFromType(directory, ".prompt")
    if len(files) == 0:
        print()
    filepath = files[0]
    task = open(filepath).read().strip()
    codes = get_code(directory)
    codes = remove_comments(codes)

    text_embedding = get_text_embedding(task)
    code_embedding = get_code_embedding(codes)
    task_code_alignment = get_cosine_similarity(text_embedding, code_embedding)

    return task_code_alignment


def main(warehouse_root):
    def write_string(writer, string):
        writer.write(string)
        print(string, end="")

    directories = []
    # 增加容错：检查 warehouse_root 是否真的存在
    if not os.path.exists(warehouse_root):
        print(f"Error: 路径不存在 {warehouse_root}")
        return

    for directory in os.listdir(warehouse_root):
        directories.append(os.path.join(warehouse_root, directory))
    directories = sorted(directories)
    directories = [directory for directory in directories if os.path.isdir(directory)]
    print("len(directories):", len(directories))

    # --- 修复开始 ---
    # 将路径中的非法字符（反斜杠、冒号）替换为下划线
    suffix = (
        warehouse_root.replace("\\", "_")
        .replace("/", "_")
        .replace(":", "")
        .replace("-", "_")
    )

    tsv_file = __file__.replace(".py", ".{}.tsv".format(suffix))

    # 确保 tsv 文件所在的父目录存在，而不是把 tsv 文件创建成一个文件夹
    tsv_dir = os.path.dirname(tsv_file)
    if not os.path.exists(tsv_dir):
        os.makedirs(tsv_dir, exist_ok=True)
    # --- 修复结束 ---

    print("tsv_file:", tsv_file)

    counter = 0
    completeness_list, executability_list, consistency_list = [], [], []

    # 确保文件可以写入
    try:
        with open(tsv_file, "a", encoding="utf-8") as writer:
            for i, directory in enumerate(directories):
                directory_basename = os.path.basename(directory)

                completeness = get_completeness(directory)
                executability = get_executability(directory)
                consistency = get_consistency(directory)

                completeness_list.append(completeness)
                executability_list.append(executability)
                consistency_list.append(consistency)

                counter += 1
                write_string(
                    writer,
                    "{}\t{:.4f}\t{:.4f}\t{:.4f}\n".format(
                        directory_basename,
                        completeness,
                        executability,
                        consistency,
                    ),
                )
    except IOError as e:
        print(f"无法写入文件 {tsv_file}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate code quality metrics for generated projects."
    )
    parser.add_argument(
        "--warehouse-root",
        required=True,
        help="Path to the warehouse directory containing generated project folders.",
    )
    args = parser.parse_args()
    main(warehouse_root=args.warehouse_root)
