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
import json
import re
from typing import List, Optional, Dict
import asyncio
import aiohttp
from tools.video_generator.base import VideoGeneratorOutput, BaseVideoGenerator
from utils.image import image_path_to_b64


class VeoVideoGenerator(BaseVideoGenerator):
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://yunwu.ai",
        t2v_model: str = "veo3-fast-frames",  # text to video
        ff2v_model: str = "veo3-fast-frames",  # first frame to video
        flf2v_model: str = "veo2-fast-frames",  # first and last frame to video
        fallback_models: Optional[Dict[str, List[str]]] = None,
    ):
        """
        all models:
            veo2
            veo2-fast
            veo2-fast-frames
            veo2-fast-components
            veo2-pro
            veo3
            veo3-fast
            veo3-pro
            veo3-pro-frames
            veo3-fast-frames
            veo3-frames

        NOTE: veo3 does not support first and last frame to video generation.
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.t2v_model = t2v_model
        self.ff2v_model = ff2v_model
        self.flf2v_model = flf2v_model
        self._resolved_endpoint = None
        self.fallback_models = fallback_models or {}
        self.poll_interval = 2.0
        self.max_poll_failures = 10

    ENDPOINT_PROFILES = [
        {
            "name": "openai_hk",
            "create_path": "/veo/v1/video/create",
            "query": {
                "type": "path",
                "path_template": "/veo/v1/video/feed/{task_id}",
            },
        },
        {
            "name": "default",
            "create_path": "/v1/video/create",
            "query": {
                "type": "query",
                "path": "/v1/video/query",
                "param": "id",
            },
        },
    ]

    def _build_endpoint_cycle(self):
        if self._resolved_endpoint is not None:
            # Use previously successful endpoint first, then fallbacks.
            profiles = [self._resolved_endpoint] + [
                profile
                for profile in self.ENDPOINT_PROFILES
                if profile["name"] != self._resolved_endpoint["name"]
            ]
        else:
            profiles = list(self.ENDPOINT_PROFILES)
        return profiles

    async def generate_single_video(
        self,
        prompt: str = "",
        reference_image_paths: List[str] = [],
    ) -> VideoGeneratorOutput:
        attempts: List[List[str]] = [reference_image_paths]
        if reference_image_paths:
            attempts.append([])

        last_error: Optional[Exception] = None

        for idx, refs in enumerate(attempts):
            try:
                return await self._generate_video_with_refs(prompt, refs)
            except RuntimeError as exc:
                last_error = exc
                error_msg = str(exc).lower()
                if refs and (
                    "unsafe prompt or images" in error_msg
                    or "uploaduserimage" in error_msg
                ):
                    logging.warning(
                        "Veo rejected the request due to safety filters; retrying without reference images."
                    )
                    continue
                raise

        if last_error:
            raise last_error
        raise RuntimeError("Video generation failed without an explicit error.")

    async def _generate_video_with_refs(
        self,
        prompt: str,
        reference_image_paths: List[str],
    ) -> VideoGeneratorOutput:
        if len(reference_image_paths) == 0:
            model_candidates = [self.t2v_model] + self.fallback_models.get("t2v", [])
        elif len(reference_image_paths) == 1:
            model_candidates = [self.ff2v_model] + self.fallback_models.get("ff2v", [])
        elif len(reference_image_paths) == 2:
            model_candidates = [self.flf2v_model] + self.fallback_models.get(
                "flf2v", []
            )
        else:
            raise ValueError("The number of reference images must be no more than 2")

        last_error: Optional[Exception] = None
        for model in model_candidates:
            try:
                return await self._generate_video_with_model(
                    prompt, reference_image_paths, model
                )
            except Exception as exc:
                logging.warning("Veo model %s failed: %s", model, exc)
                last_error = exc
                await asyncio.sleep(1)

        if last_error:
            raise last_error
        raise RuntimeError("Video generation failed across all fallback models.")

    async def _generate_video_with_model(
        self,
        prompt: str,
        reference_image_paths: List[str],
        model: str,
    ) -> VideoGeneratorOutput:
        logging.info("Calling %s to generate video...", model)

        payload = {
            "prompt": prompt,
            "model": model,
            "images": [
                image_path_to_b64(image_path, mime=True)
                for image_path in reference_image_paths
            ],
            "enhance_prompt": True,
        }
        if model.startswith("veo3"):
            payload["aspect_ratio"] = "16:9"

        candidate_profiles = self._build_endpoint_cycle()
        task_id: Optional[str] = None
        selected_profile: Optional[Dict[str, str]] = None

        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        create_failure_backoff = 2.0
        for profile in candidate_profiles:
            create_url = f"{self.base_url}{profile['create_path']}"
            attempts = 0

            while True:
                try:
                    timeout = aiohttp.ClientTimeout(total=60)
                    async with aiohttp.ClientSession(timeout=timeout) as session:
                        async with session.post(
                            create_url, headers=headers, json=payload
                        ) as response:
                            response_text = await response.text()
                            try:
                                response_json = json.loads(response_text)
                            except json.JSONDecodeError:
                                logging.error(
                                    "Error occurred while creating video generation task: "
                                    "invalid JSON response: %s",
                                    response_text,
                                )
                                raise RuntimeError(
                                    "Invalid JSON response while creating video generation task."
                                )

                            if response.status == 404 and "endpoint" in response_json:
                                logging.error(
                                    "Video generation endpoint not found on %s, response: %s",
                                    create_url,
                                    response_json,
                                )
                                break  # try next profile

                            if response.status == 429:
                                wait_seconds: Optional[int] = None
                                retry_after = response.headers.get("Retry-After")
                                if retry_after and retry_after.isdigit():
                                    wait_seconds = int(retry_after)
                                else:
                                    error_message = response_json.get("error", {}).get(
                                        "message", ""
                                    )
                                    match = re.search(
                                        r"wait:\s*(\d+)\s*seconds", error_message or ""
                                    )
                                    if match:
                                        wait_seconds = int(match.group(1))

                                wait_seconds = wait_seconds or 10
                                logging.warning(
                                    "Received 429 while creating task on %s. Backing off for %s seconds.",
                                    create_url,
                                    wait_seconds,
                                )
                                await asyncio.sleep(wait_seconds)
                                continue

                            if response.status != 200:
                                logging.error(
                                    "Error occurred while creating video generation task: "
                                    "status=%s, body=%s",
                                    response.status,
                                    response_json,
                                )
                                raise RuntimeError(
                                    "Video generation task creation failed due to non-200 status."
                                )

                            task_id = (
                                response_json.get("id")
                                or response_json.get("task_id")
                                or response_json.get("data", {}).get("id")
                                or response_json.get("data", {}).get("task_id")
                            )
                            if not task_id:
                                logging.error(
                                    "Video generation task created without task id: %s",
                                    response_json,
                                )
                                raise RuntimeError(
                                    "Missing task id in response when creating video generation task."
                                )

                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    attempts += 1
                    wait_seconds = min(create_failure_backoff, 30)
                    logging.error(
                        "Network error while creating video generation task on %s: %s. Retrying in %.1f seconds.",
                        create_url,
                        exc,
                        wait_seconds,
                    )
                    await asyncio.sleep(wait_seconds)
                    create_failure_backoff = min(create_failure_backoff * 2, 30)
                    if attempts >= 5:
                        logging.error(
                            "Exceeded maximum retries while creating task on %s.",
                            create_url,
                        )
                        break
                    continue
                except Exception as exc:
                    attempts += 1
                    logging.error(
                        "Unexpected error creating video generation task: %s", exc
                    )
                    await asyncio.sleep(min(create_failure_backoff, 30))
                    if attempts >= 5:
                        break
                    continue

                selected_profile = profile
                break

            if selected_profile is not None and task_id is not None:
                self._resolved_endpoint = selected_profile
                break
        else:
            raise RuntimeError("Unable to find a working video generation endpoint.")

        query_headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        poll_failures = 0
        while True:
            try:
                timeout = aiohttp.ClientTimeout(total=60)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    query_info = selected_profile["query"]
                    if query_info["type"] == "path":
                        query_url = f"{self.base_url}{query_info['path_template'].format(task_id=task_id)}"
                        async with session.get(
                            query_url, headers=query_headers
                        ) as response:
                            response_text = await response.text()
                    else:
                        query_url = f"{self.base_url}{query_info['path']}"
                        params = {query_info["param"]: task_id}
                        async with session.get(
                            query_url, headers=query_headers, params=params
                        ) as response:
                            response_text = await response.text()

                try:
                    payload = json.loads(response_text)
                except json.JSONDecodeError:
                    logging.error(
                        "Error occurred while querying video generation task: invalid JSON response: %s",
                        response_text,
                    )
                    raise RuntimeError(
                        "Invalid JSON response while querying video generation task."
                    )

                poll_failures = 0
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                poll_failures += 1
                wait_seconds = min(
                    self.poll_interval * (2 ** min(poll_failures, 4)), 30
                )
                logging.warning(
                    "Connection error while querying task %s: %s. Retrying in %.1f seconds.",
                    task_id,
                    exc,
                    wait_seconds,
                )
                if poll_failures >= self.max_poll_failures:
                    raise RuntimeError(
                        f"Exceeded retries while querying video generation task {task_id}"
                    ) from exc
                await asyncio.sleep(wait_seconds)
                continue
            except Exception as exc:
                poll_failures += 1
                wait_seconds = min(
                    self.poll_interval * (2 ** min(poll_failures, 4)), 30
                )
                logging.error(
                    "Unexpected error querying task %s: %s. Retrying in %.1f seconds.",
                    task_id,
                    exc,
                    wait_seconds,
                )
                if poll_failures >= self.max_poll_failures:
                    raise RuntimeError(
                        f"Exceeded retries while querying video generation task {task_id}"
                    ) from exc
                await asyncio.sleep(wait_seconds)
                continue

            status = payload.get("status")
            if status == "completed":
                logging.info(
                    "Video generation completed successfully for task %s", task_id
                )
                video_url = (
                    payload.get("video_url")
                    or payload.get("data", {}).get("video_url")
                    or payload.get("result", {}).get("video_url")
                )
                if not video_url:
                    logging.error("Completed response missing video_url: %s", payload)
                    raise RuntimeError(
                        "Video generation completed but no video_url returned."
                    )
                return VideoGeneratorOutput(fmt="url", ext="mp4", data=video_url)

            if status == "failed":
                logging.error(
                    "Video generation failed for task %s: %s", task_id, payload
                )
                raise RuntimeError(
                    f"Video generation failed for task {task_id}: {payload}"
                )

            logging.info(
                "Video generation status for task %s: %s. Waiting %.1f seconds...",
                task_id,
                status,
                self.poll_interval,
            )
            await asyncio.sleep(self.poll_interval)
