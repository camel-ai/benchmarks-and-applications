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

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType
from camel.toolkits import (
    SearchToolkit,
)  # 来自 camel-ai[web_tools] :contentReference[oaicite:3]{index=3}


PROMPT = """
Help me find **high-quality mathematics text datasets** suitable for the **SFT stage of large language model training**. These datasets should be **classic and effective for improving mathematical reasoning ability**.

**Hard Requirements:**

1. Only return **HuggingFace datasets page links**.
2. The dataset must be **directly related to mathematical problems or mathematical reasoning**.
3. Exclude datasets that **only contain mathematical symbol parsing or pure formula rendering without problem-solving context**.
4. Return **between 5 and 10 datasets**.

Please return a **strict JSON array**, with each item containing:

* **resource_name**: dataset name
* **domain_tag**: math
* **benchmark_relevance**: high / medium / low
  (based on how helpful the dataset is for benchmarks such as **GSM8K / MATH / MMLU-Math**)
* **url**: HuggingFace datasets page link
* **short_reason**: one sentence explaining what mathematical abilities or problem types the dataset covers

Do **not** include any explanatory text.
Only output the **JSON array**.
"""


async def main():
    # --- 1) 显式选模型（你可以改）
    # 最稳妥：指定一个更擅长 tool-use & 结构化输出的模型
    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI,
        model_type="gpt-5.2",  # 你也可改成 GPT_4O_MINI 等 :contentReference[oaicite:4]{index=4}
        model_config_dict={"temperature": 0.0},
    )

    search_tool = (
        SearchToolkit().search_duckduckgo
    )  # CAMEL 示例用法 :contentReference[oaicite:5]{index=5}

    agent = ChatAgent(model=model, tools=[search_tool])

    resp = await agent.astep(PROMPT)
    print(resp.msg.content)


if __name__ == "__main__":
    asyncio.run(main())
