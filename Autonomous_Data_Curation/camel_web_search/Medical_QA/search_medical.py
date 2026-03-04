import asyncio
import os

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from camel.toolkits import SearchToolkit  # 来自 camel-ai[web_tools] :contentReference[oaicite:3]{index=3}


PROMPT = """
你的目标是为【医疗类 benchmark】（如 MedQA、MMLU-Med、PubMedQA）
收集【可直接下载的医学专业书籍】作为高质量领域数据源。

⚠️ 硬性要求（必须全部满足）：
1. 只返回【医学专业书籍】（textbooks / handbooks / reference books）
2. 书籍必须【提供可直接下载的链接】（如 PDF / EPUB / MOBI）
3. 【无法直接下载的资源一律不要返回】
4. 返回数量【严格为 5 本】

书籍内容必须能够直接支持以下 benchmark 常见问题类型：
- 医学事实型问题（疾病定义、机制、症状、检查指标）
- 临床流程与多段落推理（诊断流程、治疗选择）
- 条件约束型临床决策（if-then clinical reasoning）

优先选择：
- 临床医学核心教材（internal medicine / surgery / pathology / pharmacology）
- 医学诊断与临床思维相关书籍
- 覆盖 USMLE / MedQA 风格知识体系的经典教材

允许的下载来源示例（不限于）：
- Internet Archive
- 公共教育机构或出版社的开放下载页面
- HuggingFace（如书籍型数据集）
- 其他合法公开可下载来源

请返回【严格 JSON 数组】，不要任何额外说明，每一项包含：
- resource_name：书籍名称
- domain_tag：medical
- benchmark_relevance：high / medium / low
- url：可直接下载的文件链接（必须是真实可下载链接）
- short_reason：一句话说明该书如何覆盖 MedQA / MMLU-Med / PubMedQA 的考点

⚠️ 如果你无法确认链接可直接下载，请不要返回该书。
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
