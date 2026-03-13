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
import sys

import openai
from tenacity import retry, stop_after_attempt, wait_random_exponential

from utils import log_and_print_online

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
BASE_URL = os.environ.get("OPENAI_API_BASE_URL") or os.environ.get("BASE_URL")

sys.path.append(os.path.join(os.getcwd(), "ecl"))


class OpenAIEmbedding:
    def __init__(self, **params):
        self.code_prompt_tokens = 0
        self.text_prompt_tokens = 0
        self.code_total_tokens = 0
        self.text_total_tokens = 0

        self.prompt_tokens = 0
        self.total_tokens = 0

    @retry(wait=wait_random_exponential(min=2, max=5), stop=stop_after_attempt(10))
    def get_text_embedding(self, text: str):
        if BASE_URL:
            client = openai.OpenAI(
                api_key=OPENAI_API_KEY,
                base_url=BASE_URL,
            )
        else:
            client = openai.OpenAI(api_key=OPENAI_API_KEY)

        if len(text) > 8191:
            text = text[:8190]
        response = client.embeddings.create(
            input=text, model="text-embedding-ada-002"
        ).model_dump()
        embedding = response["data"][0]["embedding"]
        log_and_print_online(
            "Get text embedding from {}:\n**[OpenAI_Usage_Info Receive]**\nprompt_tokens: {}\ntotal_tokens: {}\n".format(
                response["model"],
                response["usage"]["prompt_tokens"],
                response["usage"]["total_tokens"],
            )
        )
        self.text_prompt_tokens += response["usage"]["prompt_tokens"]
        self.text_total_tokens += response["usage"]["total_tokens"]
        self.prompt_tokens += response["usage"]["prompt_tokens"]
        self.total_tokens += response["usage"]["total_tokens"]

        return embedding

    @retry(wait=wait_random_exponential(min=10, max=60), stop=stop_after_attempt(10))
    def get_code_embedding(self, code: str):
        if BASE_URL:
            client = openai.OpenAI(
                api_key=OPENAI_API_KEY,
                base_url=BASE_URL,
            )
        else:
            client = openai.OpenAI(api_key=OPENAI_API_KEY)
        if len(code) == 0:
            code = "#"
        elif len(code) > 8191:
            code = code[0:8190]
        response = client.embeddings.create(
            input=code, model="text-embedding-ada-002"
        ).model_dump()
        embedding = response["data"][0]["embedding"]
        log_and_print_online(
            "Get code embedding from {}:\n**[OpenAI_Usage_Info Receive]**\nprompt_tokens: {}\ntotal_tokens: {}\n".format(
                response["model"],
                response["usage"]["prompt_tokens"],
                response["usage"]["total_tokens"],
            )
        )

        self.code_prompt_tokens += response["usage"]["prompt_tokens"]
        self.code_total_tokens += response["usage"]["total_tokens"]
        self.prompt_tokens += response["usage"]["prompt_tokens"]
        self.total_tokens += response["usage"]["total_tokens"]

        return embedding
