import asyncio
import os

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from camel.toolkits import SearchToolkit  # 来自 camel-ai[web_tools] :contentReference[oaicite:3]{index=3}


PROMPT = """
帮我找5条好的大模型SFT阶段数学类的教学书籍，比如几何书籍，需要经典的训练能提点的

⚠️ **强制要求：仅返回“可直接下载”的链接**  
- 仅接受 **可合法下载的 PDF / 电子书 / 扫描版**  
- 来源可以包括：  
  - 大学官网（course notes / lecture notes）  
  - 作者个人主页  
  - Internet Archive  
  - Open Library  
  - Project Gutenberg（如适用）  
- **不能下载的页面（如仅 Amazon / 豆瓣 / Goodreads 介绍页）一律不要返回**

---

### 📌 书籍要求：
1. 数学类教材，优先涵盖：
   - **几何（欧几里得几何 / 解析几何 / 初等几何证明）**
   - 数学证明方法
   - 数学竞赛或严格训练体系
2. 内容应：
   - 逻辑严谨、结构清晰
   - 具有大量经典例题或证明
   - 适合训练模型的**逐步推理（chain-of-thought）能力**
3. 书籍应具有**长期教学或学术影响力（经典性）**

---

### 📌 输出格式（Markdown，严格遵守）：
	1	书名 — 作者 — 出版年份 🔗 可下载链接：<直接下载链接> 📄 内容简介：1–2 句话概述内容 💡 训练价值说明：说明该书如何帮助提升数学推理 / 几何证明能力
---

### 📌 额外约束（必须遵守）：
- **如果找不到可下载链接，请不要返回该书**
- 链接必须是：
  - 直接指向 PDF / EPUB / DJVU  
  - 或点击后无需登录即可下载
- 仅输出 **5 本书**，不多不少

---

请严格按照以上要求输出结果。
如果你愿意，我也可以直接帮你 跑一版结果（5 本 + 可下载链接），而且可以按：
* 几何为主
* IMO / 竞赛导向
* 适合 CoT 数据合成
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
