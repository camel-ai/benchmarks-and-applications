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
from pathlib import Path
import requests
from typing import Optional
import time
import yaml


class Sora:
    """Parameters when called: img_path_lst, prompt, format_check."""

    def __init__(
        self, config_path: Path = Path("config.yml"), model: Optional[str] = None
    ):
        super().__init__()  # set attributes: cfg, logger, silent
        if config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                self.cfg: dict = yaml.safe_load(f)
        else:
            self.cfg = None

        # 从sora配置块读取配置
        sora_cfg = self.cfg["sora"]
        self.api_key = sora_cfg["API_KEY"]
        self.base_url = sora_cfg["BASE_URL"]

        if model is None:
            self.model = sora_cfg["T2V_MODEL"]
        else:
            self.model = model

        self.orientation = sora_cfg["ORIENTATION"]
        self.size = sora_cfg["SIZE"]
        self.duration = 10  # 默认10秒

        # API端点
        self.create_url = f"{self.base_url}/sora/v1/video/create"
        self.feed_url = f"{self.base_url}/sora/v1/video/feed"

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }

    def create_task(
        self,
        prompt: str,
        model: Optional[str] = None,
        orientation: Optional[str] = None,
        size: Optional[str] = None,
        duration: int = 10,
        images: list = None,
    ) -> Optional[str]:
        """
        创建视频生成任务

        Args:
            prompt: 视频生成提示词
            model: 模型名称，默认使用配置中的T2V_MODEL
            orientation: 视频方向（landscape/portrait），默认使用配置值
            size: 视频尺寸（large/medium/small），默认使用配置值
            duration: 视频时长（秒），默认10秒
            images: 图片URL列表，默认空数组

        Returns:
            任务ID，如果创建失败则返回None
        """
        if model is None:
            model = self.model
        if orientation is None:
            orientation = self.orientation
        if size is None:
            size = self.size
        if images is None:
            images = []

        payload = {
            "images": images,
            "model": model,
            "orientation": orientation,
            "size": size,
            "duration": duration,
            "prompt": prompt,
        }

        try:
            response = requests.post(
                self.create_url, headers=self.headers, json=payload
            )
            response.raise_for_status()
            data = response.json()
            task_id = data.get("id")
            status = data.get("status", "unknown")
            print(f"Task created: id={task_id}, status={status}")
            return task_id
        except requests.exceptions.RequestException as e:
            print(f"Creating task failed: {e}")
            if hasattr(e, "response") and e.response is not None:
                try:
                    error_data = e.response.json()
                    print(f"Error response: {error_data}")
                except Exception:
                    print(f"Error response text: {e.response.text}")
            return None

    def check_task_status(self, task_id: str) -> Optional[str]:
        """
        检查任务状态

        Args:
            task_id: 任务ID

        Returns:
            如果任务完成，返回视频URL；如果失败返回None；如果还在处理中返回None
        """
        status_url = f"{self.feed_url}/{task_id}"
        try:
            response = requests.get(status_url, headers=self.headers)
            response.raise_for_status()
            data = response.json()

            status = data.get("status", "unknown")

            if status == "completed":
                video_url = data.get("video_url")
                if video_url:
                    return video_url
                else:
                    print(f"Task completed but no video_url in response: {data}")
                    return None
            elif status == "failed" or status == "FAILED":
                error_msg = data.get("message", "Unknown error")
                print(f"Task failed: {error_msg}")
                print(f"Full error response: {data}")  # Added full response logging
                return None
            else:
                # pending, processing等状态
                return None

        except requests.exceptions.RequestException as e:
            print(f"Checking status failed: {e}")
            if hasattr(e, "response") and e.response is not None:
                try:
                    error_data = e.response.json()
                    print(f"Error response: {error_data}")
                except Exception:
                    print(f"Error response text: {e.response.text}")
            return None

    def query(self, prompt: str, timeout: int = 1800, check_interval: int = 60):
        """
        查询视频生成任务

        Args:
            prompt: 视频生成提示词
            timeout: 超时时间（秒），默认30分钟
            check_interval: 检查间隔（秒），默认60秒（1分钟）

        Returns:
            视频URL，如果超时或失败则返回None
        """
        print("Creating task...")
        task_id = self.create_task(prompt)
        if not task_id:
            print("Creating task failed, please check API key and internet")
            return None

        print(f"Task is created with ID: {task_id}")
        print(f"Checking task status... (timeout: {timeout}s)")

        start_time = time.time()
        last_status = None
        consecutive_errors = 0
        max_consecutive_errors = 5

        while True:
            # 检查超时
            elapsed_time = time.time() - start_time
            if elapsed_time > timeout:
                print(
                    f"\n[ERROR] Task {task_id} timed out after {timeout}s ({elapsed_time / 60:.1f} minutes)"
                )
                print(
                    f"[INFO] You can manually check the task status using task_id: {task_id}"
                )
                return None

            # 检查任务状态
            try:
                result_url = self.check_task_status(task_id)
                consecutive_errors = 0  # 重置错误计数

                if result_url:
                    elapsed_time = time.time() - start_time
                    print(
                        f"\n[SUCCESS] Task {task_id} completed in {elapsed_time:.1f}s ({elapsed_time / 60:.1f} minutes)"
                    )
                    print(f"Video URL: {result_url}")
                    return result_url

                # 检查状态是否有变化（用于显示进度）
                status_url = f"{self.feed_url}/{task_id}"
                response = requests.get(status_url, headers=self.headers, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    current_status = data.get("status", "UNKNOWN")
                    if current_status != last_status:
                        print(
                            f"\n[STATUS] Task {task_id}: {current_status} (elapsed: {elapsed_time:.0f}s)"
                        )
                        last_status = current_status

                    # 如果任务失败，立即返回
                    if current_status in ["failed", "FAILED"]:
                        error_msg = data.get("message", "Unknown error")
                        error_code = data.get("error_code", "N/A")
                        error_type = data.get("error_type", "N/A")
                        print(f"\n[ERROR] Task {task_id} failed: {error_msg}")
                        print(
                            f"[DEBUG] Error code: {error_code}, Error type: {error_type}"
                        )
                        print(f"[DEBUG] Full response data: {data}")

                        # 提供可能的原因分析
                        if (
                            "content" in error_msg.lower()
                            or "filter" in error_msg.lower()
                            or "policy" in error_msg.lower()
                        ):
                            print(
                                "[HINT] This appears to be a content filtering issue. The prompt may contain sensitive keywords."
                            )
                        elif (
                            "quota" in error_msg.lower() or "limit" in error_msg.lower()
                        ):
                            print(
                                "[HINT] This appears to be a quota/rate limit issue. Check your API key balance."
                            )
                        elif (
                            "auth" in error_msg.lower()
                            or "permission" in error_msg.lower()
                        ):
                            print(
                                "[HINT] This appears to be an authentication/permission issue. Verify your API key has Sora access."
                            )

                        return None

            except requests.exceptions.RequestException as e:
                consecutive_errors += 1
                print(
                    f"\n[WARNING] Error checking status (attempt {consecutive_errors}/{max_consecutive_errors}): {e}"
                )

                if consecutive_errors >= max_consecutive_errors:
                    print(
                        f"\n[ERROR] Too many consecutive errors. Stopping check for task {task_id}"
                    )
                    return None

            # 显示进度
            elapsed_time = time.time() - start_time
            if int(elapsed_time) % 30 == 0:  # 每30秒显示一次进度
                print(
                    f"[WAITING] Task {task_id} still processing... ({elapsed_time:.0f}s / {timeout}s)"
                )

            time.sleep(check_interval)
