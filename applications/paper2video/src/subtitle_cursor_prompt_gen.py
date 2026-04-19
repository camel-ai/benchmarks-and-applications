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
import re
import os
from os import path
from PIL import Image
from camel.models import ModelFactory
from camel.agents import ChatAgent
from camel.messages import BaseMessage


def subtitle_cursor_gen(slide_imgs_dir, prompt_path, model_config):
    model = ModelFactory.create(
        model_platform=model_config["model_platform"],
        model_type=model_config["model_type"],
        model_config_dict=model_config.get("model_config"),
        url=model_config.get("url", None),
    )
    agent = ChatAgent(
        model=model,
        system_message="",
    )

    with open(prompt_path, "r", encoding="utf-8") as f_prompt:
        task_prompt = f_prompt.read()
    slide_image_list = [
        path.join(slide_imgs_dir, name) for name in os.listdir(slide_imgs_dir)
    ]
    slide_image_list = sorted(
        slide_image_list, key=lambda x: int(re.search(r"\d+", x).group())
    )

    images = []
    for idx, img_path in enumerate(slide_image_list):
        images.append(Image.open(img_path))
    messages = BaseMessage.make_user_message(
        role_name="user", content=task_prompt, image_list=images, meta_dict={}
    )
    response = agent.step(messages)
    subtitle = response.msg.content.strip()
    return subtitle, response.info["usage"]
