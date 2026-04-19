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
import os
import yaml
import importlib


class BasePipeline:
    def __init__(
        self,
        working_dir: str = ".working_dir",
        **kwargs,
    ):
        self.working_dir = working_dir
        os.makedirs(self.working_dir, exist_ok=True)
        for key, value in kwargs.items():
            setattr(self, key, value)

    @classmethod
    def init_from_config(
        cls,
        config_path: str,
        working_dir: str = ".working_dir",
    ):
        with open(config_path, "r") as config_file:
            config = yaml.safe_load(config_file)

        components = {}
        for key, value in config.items():
            class_path = value["class_path"]
            module_name, class_name = class_path.rsplit(".", 1)
            module = importlib.import_module(module_name)
            if "init_args" in value:
                init_args = value["init_args"]
                components[key] = getattr(module, class_name)(**init_args)
            elif "config_path" in value:
                config_file_path = value["config_path"]
                components[key] = getattr(module, class_name).init_from_config(
                    config_file_path, working_dir=working_dir
                )

        return cls(**components, working_dir=working_dir)
