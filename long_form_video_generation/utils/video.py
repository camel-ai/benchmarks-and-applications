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
import logging
import os
from typing import Optional

import requests
from requests.exceptions import RequestException
from tenacity import retry, stop_after_attempt, wait_exponential


def _attempt_remove(path: str) -> None:
    if not os.path.exists(path):
        return
    try:
        os.remove(path)
    except OSError:
        logging.warning(f"Failed to remove partial file at {path}")


@retry(stop=stop_after_attempt(5), wait=wait_exponential(min=1, max=20))
def download_video(url: str, save_path: str) -> None:
    """
    Download a video file with retries and basic integrity checks.

    Supports HTTP/HTTPS proxy via environment variables:
    - HTTP_PROXY or http_proxy
    - HTTPS_PROXY or https_proxy
    - NO_PROXY or no_proxy

    Example:
        export HTTP_PROXY="http://127.0.0.1:7890"
        export HTTPS_PROXY="http://127.0.0.1:7890"
    """
    logging.info(f"Downloading video from {url} to {save_path}")

    _attempt_remove(save_path)

    try:
        # Build proxy configuration from environment variables
        proxies = {}
        http_proxy = os.getenv("HTTP_PROXY") or os.getenv("http_proxy")
        https_proxy = os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")

        if http_proxy:
            proxies["http"] = http_proxy
            logging.info(f"[Video Download] Using HTTP proxy: {http_proxy}")
        if https_proxy:
            proxies["https"] = https_proxy
            logging.info(f"[Video Download] Using HTTPS proxy: {https_proxy}")

        # Increase connection timeout from 10s to 60s for slow networks
        # Support proxy configuration
        response = requests.get(
            url, stream=True, timeout=(60, 180), proxies=proxies if proxies else None
        )
        response.raise_for_status()

        expected_size: Optional[int] = None
        if response.headers.get("content-length"):
            try:
                expected_size = int(response.headers["content-length"])
            except ValueError:
                expected_size = None

        bytes_written = 0
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                f.write(chunk)
                bytes_written += len(chunk)

        if expected_size is not None and bytes_written < expected_size:
            raise IOError(
                f"Incomplete download for {url}: expected {expected_size} bytes, got {bytes_written} bytes"
            )

        logging.info(f"Video downloaded successfully to {save_path}")
    except (RequestException, IOError) as exc:
        _attempt_remove(save_path)
        logging.error(f"Error downloading video: {exc}")
        raise
