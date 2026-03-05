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
Help me find **5 high-quality mathematics textbooks** suitable for the **SFT stage of large language model training**, especially **geometry textbooks** that are classic and effective for improving reasoning ability.

⚠️ **Mandatory Requirement: Only return resources with DIRECT downloadable links**

* Only accept **legally downloadable PDF / eBook / scanned versions**

* Allowed sources include:

  * **University websites** (course notes / lecture notes)
  * **Author personal webpages**
  * **Internet Archive**
  * **Open Library**
  * **Project Gutenberg** (if applicable)

* **Any page that cannot directly download the book (e.g., Amazon / Douban / Goodreads description pages) must NOT be returned**

---

## 📌 Book Requirements

1. The books must be **mathematics textbooks**, preferably covering:

   * **Geometry** (Euclidean geometry / analytic geometry / elementary geometric proofs)
   * Methods of **mathematical proof**
   * **Mathematical competition training** or rigorous problem-solving systems

2. The content should:

   * Be **logically rigorous and well-structured**
   * Contain **many classical examples or proofs**
   * Be suitable for training **step-by-step reasoning (Chain-of-Thought)**

3. The books should have **long-term educational or academic influence (classic status)**

---

## 📌 Output Format (Markdown — strictly follow)

1. **Book Title — Author — Publication Year**
   🔗 **Download Link:** <direct download link>
   📄 **Content Summary:** 1–2 sentences describing the book content
   💡 **Training Value:** Explain how this book helps improve mathematical reasoning or geometric proof ability

---

## 📌 Additional Constraints (Must Follow)

* **If a downloadable link cannot be found, do NOT return the book**

* The link must be:

  * A **direct link to PDF / EPUB / DJVU**, or
  * A page where the file can be **downloaded without login**

* Return **exactly 5 books**, **no more and no fewer**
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
