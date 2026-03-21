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
import dashscope.audio
from pathlib import Path
import yaml
import requests
import tempfile
from typing import Optional


class Qwentts:
    def __init__(
        self,
        config_path: Path = Path("config.yml"),
    ):
        if config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                self.cfg: dict = yaml.safe_load(f)
        else:
            self.cfg = None
        self.api_key = self.cfg["alibaba"]["API_KEY"]
        self.headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
        }
        # self.replica_id = self.cfg["Tavus"]["REP_ID"] # Not used for TTS

    def return_audio(self, text: str, output_path: Optional[Path] = None) -> Path:
        voice = self.cfg["alibaba"].get("VOICE", "Cherry")
        print(f"Generating audio with Qwen TTS (Voice: {voice}): {text[:50]}...")

        try:
            response = dashscope.audio.qwen_tts.SpeechSynthesizer.call(
                model="qwen-tts",
                api_key=self.api_key,
                text=text,
                voice=voice,
            )
        except NameError:
            raise ImportError("Please install dashscope: pip install dashscope")
        except Exception as e:
            print(f"Dashscope API call failed: {e}")
            raise

        if response.status_code == 200:
            audio_url = response["output"]["audio"]["url"]
            print(f"Audio generated successfully: {audio_url}")

            # 确定输出路径
            if output_path is None:
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
                output_path = Path(temp_file.name)
                temp_file.close()
            else:
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)

            # Download the audio file
            try:
                audio_resp = requests.get(audio_url)
                audio_resp.raise_for_status()
                with open(output_path, "wb") as f:
                    f.write(audio_resp.content)
                print(f"Audio saved to: {output_path}")
                return output_path
            except Exception as e:
                print(f"Failed to download audio from {audio_url}: {e}")
                raise
        else:
            print(f"Qwen TTS failed: {response}")
            raise RuntimeError(
                f"Qwen TTS failed with code {response.status_code}: {response.message}"
            )
