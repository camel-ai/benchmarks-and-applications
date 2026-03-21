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
OpenAI TTS 工具 - 作为Qwen TTS的替代方案
使用OpenAI的text-to-speech API生成语音
"""

from pathlib import Path
import hashlib
from openai import OpenAI


class OpenAITTS:
    """OpenAI TTS wrapper for audio generation"""

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        """
        Initialize OpenAI TTS client

        Args:
            api_key: OpenAI API key or compatible API key
            base_url: API base URL (default: OpenAI, can use third-party)
        """
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.voice = "alloy"  # Options: alloy, echo, fable, onyx, nova, shimmer
        self.model = "tts-1"  # or "tts-1-hd" for higher quality

    def return_audio(self, content: str, output_dir: str = "output/audio") -> str:
        """
        Generate audio from text using OpenAI TTS

        Args:
            content: Text content to convert to speech
            output_dir: Directory to save audio file

        Returns:
            Path to generated audio file
        """
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Generate filename based on content hash
        content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
        audio_file = output_path / f"audio_{content_hash}.mp3"

        # Check if audio already exists (cache)
        if audio_file.exists():
            print(f"✓ Using cached audio: {audio_file.name}")
            return str(audio_file)

        print(
            f"Generating audio with OpenAI TTS (Voice: {self.voice}): {content[:50]}..."
        )

        try:
            # Generate speech
            response = self.client.audio.speech.create(
                model=self.model, voice=self.voice, input=content
            )

            # Save to file
            response.stream_to_file(str(audio_file))

            print(f"✓ Audio generated successfully: {audio_file.name}")
            return str(audio_file)

        except Exception as e:
            raise RuntimeError(f"OpenAI TTS failed: {str(e)}")

    def set_voice(self, voice: str):
        """
        Set voice for TTS

        Args:
            voice: Voice name (alloy, echo, fable, onyx, nova, shimmer)
        """
        valid_voices = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
        if voice in valid_voices:
            self.voice = voice
        else:
            print(f"⚠️  Invalid voice '{voice}'. Using default 'alloy'.")
            print(f"   Valid voices: {', '.join(valid_voices)}")


# For backwards compatibility
class OpenaiTTS(OpenAITTS):
    """Alias for OpenAITTS"""

    pass
