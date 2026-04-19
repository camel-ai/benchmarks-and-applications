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
import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import aiohttp

from tools.video_generator.base import BaseVideoGenerator, VideoGeneratorOutput
from utils.image import image_path_to_b64


class RateLimitError(RuntimeError):
    """Raised when the Sora API indicates the caller is rate limited."""

    def __init__(self, message: str, metadata: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.metadata = metadata or {}


class SoraGenerationError(RuntimeError):
    """Raised when a Sora task fails but we still want to preserve metadata."""

    def __init__(self, message: str, metadata: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.metadata = metadata or {}


class ModelUnavailableError(SoraGenerationError):
    """Raised when a specific model/distributor is unavailable so caller can try fallback."""


class SoraVideoGenerator(BaseVideoGenerator):
    """Video generator client for the sora-2 API exposed by api.openai-hk.com."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai-hk.com",
        model: str = "sora-2",
        fallback_models: Optional[List[str]] = None,
        orientation: Optional[str] = "landscape",
        size: Optional[str] = "1280x720",
        duration: Optional[int] = 10,
        poll_interval: float = 2.0,
        max_retries_per_model: int = 3,
        endpoint_profiles: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.models = [model] + (fallback_models or [])
        self.orientation = orientation
        self.size = size
        self.duration = int(duration) if duration is not None else None
        self.poll_interval = poll_interval
        self.max_retries_per_model = max(1, max_retries_per_model)
        self.endpoint_profiles = endpoint_profiles or [
            {
                "name": "official",
                "create": "/v1/videos",
                "feed": "/v1/videos/{task_id}",
            },
            {
                "name": "sora",
                "create": "/sora/v1/video/create",
                "feed": "/sora/v1/video/feed/{task_id}",
            },
            {
                "name": "default",
                "create": "/v1/video/create",
                "feed": "/v1/video/feed/{task_id}",
            },
            {
                "name": "alt",
                "create": "/sora/v1/videos",
                "feed": "/sora/v1/videos/{task_id}",
            },
        ]

    @staticmethod
    def _payload_indicates_rate_limit(payload: Any) -> bool:
        if not payload:
            return False

        def _walk(obj):
            if isinstance(obj, dict):
                for value in obj.values():
                    yield from _walk(value)
            elif isinstance(obj, list):
                for item in obj:
                    yield from _walk(item)
            elif isinstance(obj, str):
                yield obj.lower()

        for msg in _walk(payload):
            if "too many requests" in msg:
                return True
        return False

    @staticmethod
    def _normalize_size(model: str, requested_size: Optional[str]) -> Optional[str]:
        if requested_size is None:
            return None
        model_key = model.split(":")[0]
        allowed_sizes = {
            "sora-2": {"1280x720", "720x1280"},
            "sora-2-pro": {"1280x720", "720x1280", "1024x1792", "1792x1024"},
        }
        valid = allowed_sizes.get(model_key)
        if not valid:
            return requested_size
        if requested_size not in valid:
            logging.warning(
                "Requested size %s not supported by %s; using %s instead.",
                requested_size,
                model_key,
                next(iter(valid)),
            )
            return next(iter(valid))
        return requested_size

    @staticmethod
    def _payload_contains_real_person_block(metadata: Optional[Dict[str, Any]]) -> bool:
        if not metadata:
            return False
        payload = metadata.get("payload") if isinstance(metadata, dict) else metadata
        if not payload:
            return False

        phrases = [
            "\u5199\u5b9e\u4eba\u7269",  # "realistic character" (Chinese API phrase)
            "realistic person",
            "real-person",
            "realistic human",
        ]

        def _walk(obj):
            if isinstance(obj, dict):
                for value in obj.values():
                    yield from _walk(value)
            elif isinstance(obj, list):
                for item in obj:
                    yield from _walk(item)
            elif isinstance(obj, str):
                yield obj.lower()

        for msg in _walk(payload):
            for phrase in phrases:
                if phrase.lower() in msg:
                    return True
        return False

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str],
    ) -> VideoGeneratorOutput:
        last_error: Optional[Exception] = None

        reference_variants = [reference_image_paths]
        if reference_image_paths:
            reference_variants.append([])

        for refs in reference_variants:
            drop_reference_requested = False
            for model in self.models:
                for attempt in range(1, self.max_retries_per_model + 1):
                    try:
                        return await self._generate_with_model(model, prompt, refs)
                    except RateLimitError as exc:
                        last_error = exc
                        backoff = min(self.poll_interval * attempt, 30)
                        logging.warning(
                            "Sora model %s rate limited on attempt %s/%s: %s; backing off %.1f seconds.",
                            model,
                            attempt,
                            self.max_retries_per_model,
                            exc,
                            backoff,
                        )
                        await asyncio.sleep(backoff)
                    except ModelUnavailableError as exc:
                        logging.warning(
                            "Sora model %s unavailable: %s; trying fallback model.",
                            model,
                            exc,
                        )
                        last_error = exc
                        break
                    except SoraGenerationError as exc:
                        metadata = getattr(exc, "metadata", {}) or {}
                        if refs and self._payload_contains_real_person_block(metadata):
                            logging.warning(
                                "Sora rejected reference images due to realistic-person policy; retrying without references."
                            )
                            drop_reference_requested = True
                            break
                        last_error = exc
                    except Exception as exc:
                        logging.warning("Sora model %s failed: %s", model, exc)
                        last_error = exc
                        break
                if drop_reference_requested or (
                    last_error and not isinstance(last_error, RateLimitError)
                ):
                    break
            if drop_reference_requested:
                continue
            if last_error:
                break

        if last_error:
            raise last_error
        raise RuntimeError("Sora video generation failed without specific error.")

    async def _generate_with_model(
        self,
        model: str,
        prompt: str,
        reference_image_paths: List[str],
    ) -> VideoGeneratorOutput:
        normalized_size = self._normalize_size(model, self.size)
        payload = {
            "prompt": prompt,
            "model": model,
        }
        if self.orientation:
            payload["orientation"] = self.orientation
        if normalized_size:
            payload["size"] = normalized_size
        if self.duration is not None:
            payload["seconds"] = self.duration

        images_payload: List[str] = []
        for image_path in reference_image_paths:
            if not image_path or not os.path.exists(image_path):
                logging.warning(
                    "Skipping missing reference image for Sora payload: %s", image_path
                )
                continue
            try:
                images_payload.append(image_path_to_b64(image_path, mime=True))
            except OSError as exc:
                logging.warning(
                    "Failed to load reference image %s for Sora payload: %s",
                    image_path,
                    exc,
                )
        payload["images"] = images_payload

        logging.info("Submitting Sora task with model %s", model)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }

        call_events: List[Dict[str, Any]] = []

        async with aiohttp.ClientSession() as session:
            logging.info("Submitting Sora video generation task...")

            response_json: Optional[Dict[str, Any]] = None
            selected_profile: Optional[Dict[str, str]] = None

            for profile in self.endpoint_profiles:
                create_url = f"{self.base_url}{profile['create']}"
                request_payload = dict(payload)
                if profile["name"] != "official" and "seconds" in request_payload:
                    request_payload["duration"] = request_payload.pop("seconds")
                backoff = self.poll_interval

                while True:
                    async with session.post(
                        create_url, headers=headers, json=request_payload
                    ) as response:
                        response_text = await response.text()
                        request_id = response.headers.get("X-Request-ID")
                        call_events.append(
                            {
                                "event": "create",
                                "ts": time.time(),
                                "status": response.status,
                                "model": model,
                                "references": len(images_payload),
                                "endpoint": profile["name"],
                                "body": response_text[:1024],
                                "request_id": request_id,
                            }
                        )
                        if response.status == 429:
                            logging.warning(
                                "Sora video generation creation hit 429 on %s; backing off %.1f seconds.",
                                profile["name"],
                                backoff,
                            )
                            await asyncio.sleep(backoff)
                            backoff = min(backoff * 2, 30)
                            continue
                        if response.status == 404:
                            logging.warning(
                                "Endpoint %s returned 404 for Sora creation; trying next endpoint. Body=%s",
                                profile["name"],
                                response_text.strip(),
                            )
                            break  # try next endpoint profile
                        if response.status not in (200, 202):
                            logging.error(
                                "Failed to create Sora video generation task on %s: status=%s, body=%s",
                                profile["name"],
                                response.status,
                                response_text,
                            )
                            if response.status == 500 and "429" in response_text:
                                raise RateLimitError(
                                    f"Sora API returned 429 inside 500 response: {response_text}",
                                    metadata={
                                        "events": call_events,
                                        "endpoint": profile["name"],
                                        "request_id": request_id,
                                    },
                                )
                            if response.status in (503, 404):
                                error_payload: Optional[Dict[str, Any]] = None
                                try:
                                    error_payload = json.loads(response_text)
                                except Exception:
                                    error_payload = None
                                if error_payload:
                                    code = error_payload.get("error", {}).get(
                                        "code"
                                    ) or error_payload.get("code")
                                    message = (
                                        error_payload.get("error", {}).get("message")
                                        or error_payload.get("message")
                                        or ""
                                    )
                                    if (
                                        code == "model_not_found"
                                        or "\u65e0\u53ef\u7528\u6e20\u9053"
                                        in message  # "no available channel" (Chinese API error)
                                        or "model not found" in message.lower()
                                    ):
                                        raise ModelUnavailableError(
                                            f"Sora model unavailable on {profile['name']}: {message}",
                                            metadata={
                                                "events": call_events,
                                                "payload": error_payload,
                                                "endpoint": profile["name"],
                                                "request_id": request_id,
                                            },
                                        )
                            raise SoraGenerationError(
                                f"Sora video generation task creation failed with status {response.status}",
                                metadata={
                                    "events": call_events,
                                    "endpoint": profile["name"],
                                    "request_id": request_id,
                                },
                            )

                        try:
                            response_json = await response.json()
                        except Exception as exc:
                            logging.error(
                                "Invalid JSON while creating Sora task: %s",
                                response_text,
                            )
                            raise SoraGenerationError(
                                "Failed to parse Sora task creation response",
                                metadata={
                                    "events": call_events,
                                    "endpoint": profile["name"],
                                    "request_id": request_id,
                                },
                            ) from exc
                        if self._payload_indicates_rate_limit(response_json):
                            logging.warning(
                                "Sora create response for model %s indicated rate limiting; backing off %.1f seconds.",
                                model,
                                backoff,
                            )
                            await asyncio.sleep(backoff)
                            backoff = min(backoff * 2, 30)
                            continue
                        selected_profile = profile
                        break

                    if response_json is not None and selected_profile is not None:
                        break

                if response_json is not None and selected_profile is not None:
                    break
            else:
                raise SoraGenerationError(
                    "All Sora endpoints failed during task creation.",
                    metadata={"events": call_events},
                )

            feed_template = selected_profile["feed"]

            task_id = (
                response_json.get("id")
                or response_json.get("task_id")
                or response_json.get("data", {}).get("id")
            )
            if not task_id:
                logging.error(
                    "Sora task creation response missing task id: %s", response_json
                )
                raise SoraGenerationError(
                    "Sora task creation response missing task id",
                    metadata={"events": call_events},
                )

            feed_url = f"{self.base_url}{feed_template.format(task_id=task_id)}"

            while True:
                logging.debug("Polling Sora task %s...", task_id)
                try:
                    async with session.get(feed_url, headers=headers) as poll_response:
                        poll_text = await poll_response.text()
                        poll_request_id = poll_response.headers.get("X-Request-ID")
                        call_events.append(
                            {
                                "event": "poll",
                                "ts": time.time(),
                                "status": poll_response.status,
                                "task_id": task_id,
                                "body": poll_text[:1024],
                                "request_id": poll_request_id,
                            }
                        )
                        if poll_response.status == 429:
                            logging.warning(
                                "Polling Sora task %s hit 429; backing off %.1f seconds.",
                                task_id,
                                self.poll_interval,
                            )
                            await asyncio.sleep(self.poll_interval)
                            continue
                        if poll_response.status != 200:
                            logging.error(
                                "Failed to poll Sora task %s: status=%s, body=%s",
                                task_id,
                                poll_response.status,
                                poll_text,
                            )
                            raise SoraGenerationError(
                                f"Sora task polling failed with status {poll_response.status}",
                                metadata={
                                    "task_id": task_id,
                                    "events": call_events,
                                },
                            )
                        try:
                            poll_json = await poll_response.json()
                        except Exception as exc:
                            logging.error(
                                "Invalid JSON while polling Sora task %s: %s",
                                task_id,
                                poll_text,
                            )
                            raise SoraGenerationError(
                                "Failed to parse Sora task polling response",
                                metadata={
                                    "task_id": task_id,
                                    "events": call_events,
                                },
                            ) from exc
                except Exception:
                    logging.exception(
                        "Error polling Sora task %s, retrying shortly", task_id
                    )
                    await asyncio.sleep(self.poll_interval)
                    continue

                status = poll_json.get("status")
                if status == "completed":
                    video_url = (
                        poll_json.get("video_url")
                        or poll_json.get("data", {}).get("video_url")
                        or poll_json.get("result", {}).get("video_url")
                    )
                    if not video_url:
                        logging.error(
                            "Completed Sora task missing video_url: %s", poll_json
                        )
                        raise SoraGenerationError(
                            "Sora task completed without a video URL",
                            metadata={
                                "task_id": task_id,
                                "events": call_events,
                                "final_status": status,
                            },
                        )
                    logging.info("Sora video generation task %s completed", task_id)
                    metadata = {
                        "task_id": task_id,
                        "model": model,
                        "reference_image_count": len(images_payload),
                        "events": call_events,
                        "final_status": status,
                        "orientation": self.orientation,
                        "size": self.size,
                        "duration": self.duration,
                        "endpoint": selected_profile["name"],
                        "request_id": poll_request_id,
                    }
                    return VideoGeneratorOutput(
                        fmt="url", ext="mp4", data=video_url, metadata=metadata
                    )

                if status == "failed":
                    if self._payload_indicates_rate_limit(poll_json):
                        raise RateLimitError(
                            f"Sora task {task_id} hit rate limit while polling.",
                            metadata={
                                "task_id": task_id,
                                "events": call_events,
                                "payload": poll_json,
                                "endpoint": selected_profile["name"],
                                "request_id": poll_request_id,
                            },
                        )
                    logging.error(
                        "Sora video generation task %s failed: %s", task_id, poll_json
                    )
                    raise SoraGenerationError(
                        f"Sora video generation failed for task {task_id}: {poll_json}",
                        metadata={
                            "task_id": task_id,
                            "events": call_events,
                            "final_status": status,
                            "model": model,
                            "reference_image_count": len(images_payload),
                            "payload": poll_json,
                            "endpoint": selected_profile["name"],
                            "request_id": poll_request_id,
                        },
                    )

            logging.info(
                "Sora task %s status=%s; waiting %.1f seconds...",
                task_id,
                status,
                self.poll_interval,
            )
            await asyncio.sleep(self.poll_interval)
