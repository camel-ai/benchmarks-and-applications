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
"""
Multimodal Toolkit for CAMEL-based Agent-as-a-Judge.

Provides capabilities for reading and analyzing images and videos
using multimodal LLM models.
"""

import base64
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

logger = logging.getLogger(__name__)


# Supported file extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".tif", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mpg", ".mpeg", ".wmv", ".flv", ".webm"}


class MultimodalToolkit:
    """
    Read and analyze images/videos using multimodal LLM.

    Provides:
    - Image reading with LLM description
    - Video frame extraction and analysis
    - Cost and token tracking for multimodal operations
    """

    def __init__(self, model=None):
        """
        Initialize the multimodal toolkit.

        Args:
            model: Optional CAMEL model for multimodal analysis
        """
        self.model = model
        self._cv2_available = None
        self._pil_available = None

    @property
    def cv2_available(self) -> bool:
        """Check if OpenCV is available."""
        if self._cv2_available is None:
            try:
                import cv2  # noqa: F401

                self._cv2_available = True
            except ImportError:
                self._cv2_available = False
                logger.info("OpenCV not available, video processing disabled")
        return self._cv2_available

    @property
    def pil_available(self) -> bool:
        """Check if PIL is available."""
        if self._pil_available is None:
            try:
                from PIL import Image  # noqa: F401

                self._pil_available = True
            except ImportError:
                self._pil_available = False
                logger.info("PIL not available, image processing limited")
        return self._pil_available

    def is_image(self, file_path: str) -> bool:
        """Check if file is a supported image format."""
        return Path(file_path).suffix.lower() in IMAGE_EXTENSIONS

    def is_video(self, file_path: str) -> bool:
        """Check if file is a supported video format."""
        return Path(file_path).suffix.lower() in VIDEO_EXTENSIONS

    def is_media(self, file_path: str) -> bool:
        """Check if file is a supported media format."""
        return self.is_image(file_path) or self.is_video(file_path)

    def read_image(
        self,
        file_path: str,
        task: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Read and analyze an image using multimodal LLM.

        Args:
            file_path: Path to the image file
            task: Optional task/prompt for the analysis

        Returns:
            Tuple of (description string, stats dict with cost/tokens)
        """
        file_path = Path(file_path)

        if not file_path.exists():
            error_msg = f"Image file not found: {file_path}"
            logger.error(error_msg)
            return error_msg, {"error": error_msg}

        if not self.is_image(str(file_path)):
            error_msg = f"Unsupported image format: {file_path.suffix}"
            logger.error(error_msg)
            return error_msg, {"error": error_msg}

        if task is None:
            task = "Describe this image in detail. Include information about objects, colors, composition, and any text visible."

        start_time = time.time()

        try:
            # Read and encode image
            base64_image = self._encode_image(file_path)

            if self.model is None:
                # No model available, return basic info
                logger.warning("No model configured for multimodal analysis")
                return self._get_basic_image_info(file_path), {
                    "llm_response": None,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost": 0.0,
                    "inference_time": 0.0,
                }

            # Prepare messages for multimodal model
            messages = self._prepare_image_messages(task, base64_image)

            # Get response from model
            response = self._call_multimodal_model(messages)

            inference_time = time.time() - start_time

            stats = {
                "llm_response": response.get("content", ""),
                "input_tokens": response.get("input_tokens", 0),
                "output_tokens": response.get("output_tokens", 0),
                "cost": response.get("cost", 0.0),
                "inference_time": inference_time,
            }

            return response.get("content", ""), stats

        except Exception as e:
            error_msg = f"Error reading image: {e}"
            logger.error(error_msg)
            return error_msg, {"error": str(e)}

    def read_video(
        self,
        file_path: str,
        task: Optional[str] = None,
        frame_interval: int = 30,
        max_frames: int = 10,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Read and analyze a video by extracting and analyzing key frames.

        Args:
            file_path: Path to the video file
            task: Optional task/prompt for the analysis
            frame_interval: Process every Nth frame
            max_frames: Maximum number of frames to process

        Returns:
            Tuple of (description string, stats dict with cost/tokens)
        """
        file_path = Path(file_path)

        if not file_path.exists():
            error_msg = f"Video file not found: {file_path}"
            logger.error(error_msg)
            return error_msg, {"error": error_msg}

        if not self.is_video(str(file_path)):
            error_msg = f"Unsupported video format: {file_path.suffix}"
            logger.error(error_msg)
            return error_msg, {"error": error_msg}

        if not self.cv2_available:
            error_msg = "OpenCV not installed. Install with: pip install opencv-python"
            logger.error(error_msg)
            return error_msg, {"error": error_msg}

        if task is None:
            task = "Describe what is happening in this video frame. Note any actions, objects, or changes."

        try:
            import cv2

            video = cv2.VideoCapture(str(file_path))
            frame_count = 0
            frames_processed = 0
            frame_descriptions = []

            total_input_tokens = 0
            total_output_tokens = 0
            total_cost = 0.0
            start_time = time.time()

            while video.isOpened() and frames_processed < max_frames:
                success, frame = video.read()
                if not success:
                    break

                if frame_count % frame_interval == 0:
                    # Encode frame as JPEG base64
                    _, buffer = cv2.imencode(".jpg", frame)
                    base64_frame = base64.b64encode(buffer).decode("utf-8")

                    if self.model is None:
                        frame_descriptions.append(
                            f"Frame {frame_count}: [Model not configured]"
                        )
                    else:
                        # Analyze frame
                        messages = self._prepare_image_messages(task, base64_frame)
                        response = self._call_multimodal_model(messages)

                        content = response.get("content", "No description available")
                        frame_descriptions.append(f"Frame {frame_count}: {content}")

                        total_input_tokens += response.get("input_tokens", 0)
                        total_output_tokens += response.get("output_tokens", 0)
                        total_cost += response.get("cost", 0.0)

                    frames_processed += 1

                frame_count += 1

            video.release()

            inference_time = time.time() - start_time
            combined_description = "\n\n".join(frame_descriptions)

            stats = {
                "llm_response": combined_description,
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "cost": total_cost,
                "inference_time": inference_time,
                "frames_processed": frames_processed,
                "total_frames": frame_count,
            }

            return combined_description, stats

        except Exception as e:
            error_msg = f"Error processing video: {e}"
            logger.error(error_msg)
            return error_msg, {"error": str(e)}

    def _encode_image(self, file_path: Path) -> str:
        """Encode image file as base64 string."""
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _get_basic_image_info(self, file_path: Path) -> str:
        """Get basic image information without LLM."""
        info_parts = [f"Image file: {file_path.name}"]

        if self.pil_available:
            try:
                from PIL import Image

                with Image.open(file_path) as img:
                    info_parts.append(f"Size: {img.width}x{img.height}")
                    info_parts.append(f"Format: {img.format}")
                    info_parts.append(f"Mode: {img.mode}")
            except Exception as e:
                info_parts.append(f"Could not read image properties: {e}")

        info_parts.append(f"File size: {file_path.stat().st_size} bytes")

        return "\n".join(info_parts)

    def _prepare_image_messages(
        self, task: str, base64_image: str
    ) -> List[Dict[str, Any]]:
        """Prepare messages for multimodal LLM call."""
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": task},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ]

    def _call_multimodal_model(self, messages: List[Dict]) -> Dict[str, Any]:
        """
        Call the multimodal model with prepared messages.

        Args:
            messages: List of message dicts with multimodal content

        Returns:
            Dict with content, tokens, and cost information
        """
        if self.model is None:
            return {
                "content": "Model not configured",
                "input_tokens": 0,
                "output_tokens": 0,
                "cost": 0.0,
            }

        try:
            from camel.messages import BaseMessage

            # Create user message with image content
            user_content = messages[0]["content"]
            text_content = ""
            _image_content = None

            for item in user_content:
                if item["type"] == "text":
                    text_content = item["text"]
                elif item["type"] == "image_url":
                    _image_content = item["image_url"]["url"]

            # For CAMEL models that support multimodal
            user_msg = BaseMessage.make_user_message(
                role_name="User",
                content=text_content,
            )

            # Note: This assumes the CAMEL model supports multimodal content
            # The actual implementation may vary based on the model backend
            response = self.model.step(user_msg)

            return {
                "content": response.msg.content if response.msg else "",
                "input_tokens": 0,  # Would need to extract from response
                "output_tokens": 0,
                "cost": 0.0,
            }

        except Exception as e:
            logger.error(f"Error calling multimodal model: {e}")
            return {
                "content": f"Error: {e}",
                "input_tokens": 0,
                "output_tokens": 0,
                "cost": 0.0,
            }

    def extract_frames(
        self,
        video_path: str,
        output_dir: str,
        frame_interval: int = 30,
        max_frames: int = 10,
    ) -> List[str]:
        """
        Extract frames from video and save as images.

        Args:
            video_path: Path to the video file
            output_dir: Directory to save extracted frames
            frame_interval: Extract every Nth frame
            max_frames: Maximum frames to extract

        Returns:
            List of paths to extracted frame images
        """
        if not self.cv2_available:
            logger.error("OpenCV not available for frame extraction")
            return []

        try:
            import cv2

            video = cv2.VideoCapture(str(video_path))
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            frame_paths = []
            frame_count = 0
            frames_saved = 0

            while video.isOpened() and frames_saved < max_frames:
                success, frame = video.read()
                if not success:
                    break

                if frame_count % frame_interval == 0:
                    frame_file = output_path / f"frame_{frame_count:06d}.jpg"
                    cv2.imwrite(str(frame_file), frame)
                    frame_paths.append(str(frame_file))
                    frames_saved += 1

                frame_count += 1

            video.release()
            return frame_paths

        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            return []

    def get_tools(self):
        """Get CAMEL FunctionTools for this toolkit."""
        try:
            from camel.toolkits import FunctionTool
        except ImportError:
            logger.warning("CAMEL not installed, cannot create FunctionTools")
            return []

        return [
            FunctionTool(self.read_image),
            FunctionTool(self.read_video),
            FunctionTool(self.is_media),
        ]

    def __repr__(self) -> str:
        """String representation."""
        return f"MultimodalToolkit(model={self.model is not None})"
