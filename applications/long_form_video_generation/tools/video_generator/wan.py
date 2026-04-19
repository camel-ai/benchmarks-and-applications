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
import logging
import http.client
import json
import mimetypes
import os
from typing import List

import requests

from tools.video_generator.base import BaseVideoGenerator, VideoGeneratorOutput

RUNNINGHUB_HOST = "www.runninghub.cn"


def upload2runninghub(api_key: str, image_path: str) -> str:
    """Upload an image to RunningHub and return the uploaded file name."""
    filename = os.path.basename(image_path)
    file_type = mimetypes.guess_type(image_path)[0] or "application/octet-stream"

    with open(image_path, "rb") as image_file:
        files = {
            "file": (filename, image_file, file_type),
        }
        data = {
            "apiKey": api_key,
            "fileType": "image",
        }

        response = requests.post(
            f"https://{RUNNINGHUB_HOST}/task/openapi/upload",
            data=data,
            files=files,
            timeout=30,
        )

    raw = response.text
    if response.status_code != 200:
        logging.error(
            "Failed to upload reference image to RunningHub: "
            f"status={response.status_code}, body={raw}"
        )
        raise RuntimeError("Upload reference image to RunningHub failed.")

    try:
        payload = response.json()
    except json.JSONDecodeError as exc:
        logging.error(f"Failed to parse upload response JSON: {raw}")
        raise RuntimeError(
            "Invalid response when uploading reference image to RunningHub."
        ) from exc

    file_name = payload.get("data", {}).get("fileName")
    if not file_name:
        logging.error(f"Upload response missing fileName: {payload}")
        raise RuntimeError("RunningHub upload response is missing fileName.")

    return file_name


class WanVideoGenerator(BaseVideoGenerator):
    def __init__(
        self,
        api_key: str,
        ff2v_model: str = "wan 2.2 ff2v",
        flf2v_model: str = "wan 2.2 flf2v",
    ):
        self.api_key = api_key
        self.ff2v_model = ff2v_model
        self.flf2v_model = flf2v_model

    async def generate_single_video(
        self,
        prompt: str = "",
        reference_image_paths: List[str] = None,
    ) -> VideoGeneratorOutput:
        if not reference_image_paths:
            raise ValueError(
                "WanVideoGenerator requires at least one reference image path."
            )

        if len(reference_image_paths) > 2:
            raise ValueError("WanVideoGenerator supports at most two reference images.")

        field_values = [
            upload2runninghub(self.api_key, path) for path in reference_image_paths
        ]

        if len(reference_image_paths) == 1:
            model = self.ff2v_model
            workflow_id = "1967890630330449922"
            node_info_list = [
                {"nodeId": "67", "fieldName": "image", "fieldValue": field_values[0]},
                {"nodeId": "102", "fieldName": "text", "fieldValue": prompt},
            ]
        else:
            model = self.flf2v_model
            workflow_id = "1967861144633376769"
            node_info_list = [
                {"nodeId": "204", "fieldName": "image", "fieldValue": field_values[0]},
                {"nodeId": "205", "fieldName": "image", "fieldValue": field_values[1]},
                {"nodeId": "119", "fieldName": "text", "fieldValue": prompt},
            ]

        logging.info(f"Calling {model} to generate video...")

        create_payload = json.dumps(
            {
                "apiKey": self.api_key,
                "workflowId": workflow_id,
                "nodeInfoList": node_info_list,
            }
        )
        headers = {
            "Host": RUNNINGHUB_HOST,
            "Content-Type": "application/json",
        }

        task_id = await self._create_task(create_payload, headers)
        return await self._wait_for_completion(task_id, headers)

    async def _create_task(self, payload: str, headers: dict) -> str:
        while True:
            conn = http.client.HTTPSConnection(RUNNINGHUB_HOST)
            conn.request("POST", "/task/openapi/create", payload, headers)
            raw = conn.getresponse().read().decode("utf-8", errors="ignore")
            conn.close()

            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                logging.error(f"Video generation request returned invalid JSON: {raw}")
                await asyncio.sleep(1)
                continue

            task_info = data.get("data")
            task_id = (task_info or {}).get("taskId")
            if task_id:
                return task_id

            logging.error(
                "Video generation request failed: "
                f"{data.get('msg') or data}. Retrying in 1 second..."
            )
            await asyncio.sleep(1)

    async def _wait_for_completion(
        self, task_id: str, headers: dict
    ) -> VideoGeneratorOutput:
        payload = json.dumps(
            {
                "apiKey": self.api_key,
                "taskId": task_id,
            }
        )

        while True:
            conn = http.client.HTTPSConnection(RUNNINGHUB_HOST)
            conn.request("POST", "/task/openapi/status", payload, headers)
            status_raw = conn.getresponse().read().decode("utf-8", errors="ignore")
            conn.close()

            try:
                status_data = json.loads(status_raw)
            except json.JSONDecodeError:
                logging.error(
                    f"Video generation status returned invalid JSON: {status_raw}"
                )
                await asyncio.sleep(1)
                continue

            status = status_data.get("data")

            if status == "SUCCESS":
                conn = http.client.HTTPSConnection(RUNNINGHUB_HOST)
                conn.request("POST", "/task/openapi/outputs", payload, headers)
                output_raw = conn.getresponse().read().decode("utf-8", errors="ignore")
                conn.close()

                try:
                    output_data = json.loads(output_raw)
                    video_url = output_data["data"][0]["fileUrl"]
                except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
                    logging.error(f"Video generation output missing URL: {output_raw}")
                    raise RuntimeError("Failed to parse Wan video output.") from exc

                return VideoGeneratorOutput(fmt="url", ext="mp4", data=video_url)

            if status == "FAILED":
                logging.error(f"Wan video generation failed: {status_data}")
                raise RuntimeError("Wan video generation failed.")

            logging.info(
                f"Wan video generation status: {status}. Waiting 1 second before retrying..."
            )
            await asyncio.sleep(1)
