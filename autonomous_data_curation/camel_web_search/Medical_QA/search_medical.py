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
import os

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from camel.toolkits import SearchToolkit  


PROMPT = """
Your task is to collect medical textbooks that can serve as high-quality domain data sources for medical benchmarks such as MedQA, MMLU-Med, and PubMedQA.

⚠️ Hard Requirements (all must be satisfied):

Only return medical professional books (textbooks / handbooks / reference books).

Each book must provide a direct downloadable link (PDF / EPUB / MOBI).

Resources that cannot be directly downloaded must NOT be returned.

The total number of returned books must be exactly 5.

The book content must be able to directly support common question types in these benchmarks, including:

Medical factual questions (disease definitions, mechanisms, symptoms, diagnostic indicators)

Clinical workflow and multi-paragraph reasoning (diagnostic procedures, treatment selection)

Conditional clinical decision making (if-then clinical reasoning)

Preferred book types:

Core clinical medicine textbooks (internal medicine / surgery / pathology / pharmacology)

Books related to medical diagnosis and clinical reasoning

Classic textbooks covering USMLE / MedQA-style medical knowledge systems

Allowed download sources include (but are not limited to):

Internet Archive

Open download pages from public educational institutions or publishers

HuggingFace (e.g., book-style datasets)

Other legally accessible public download sources

Please return a strict JSON array, with no additional explanation.
Each item must contain the following fields:

resource_name: name of the book

domain_tag: medical

benchmark_relevance: high / medium / low

url: direct downloadable file link (must be a real downloadable link)

short_reason: one sentence explaining how the book covers knowledge required for MedQA / MMLU-Med / PubMedQA

⚠️ If you cannot confirm that the link is directly downloadable, do not include that book.
"""

async def main():
    # --- 1) 显式选模型（你可以改）
    # 最稳妥：指定一个更擅长 tool-use & 结构化输出的模型
    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI,
        model_type="gpt-5.2",   # 你也可改成 GPT_4O_MINI 等 :contentReference[oaicite:4]{index=4}
        model_config_dict={"temperature": 0.0},
    )

    # --- 2) 注入“真的能上网”的搜索工具
    search_tool = SearchToolkit().search_duckduckgo  # CAMEL 示例用法 :contentReference[oaicite:5]{index=5}

    agent = ChatAgent(model=model, tools=[search_tool])

    resp = await agent.astep(PROMPT)
    print(resp.msg.content)

if __name__ == "__main__":
    asyncio.run(main())
