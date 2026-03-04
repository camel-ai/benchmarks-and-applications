import asyncio
import os

from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from camel.toolkits import SearchToolkit  # 来自 camel-ai[web_tools] :contentReference[oaicite:3]{index=3}


PROMPT = """
帮我找5条好的大模型SFT阶段代码类的文本数据集，需要经典的训练能提点的

硬性要求：
1. 只返回 HuggingFace datasets 页面链接
2. 数据集必须包含真实代码（如 Python / C++ / Java 等）
3. 排除仅包含代码注释或自然语言描述而无代码主体的数据
4. 返回数量控制在 5–10 个

请返回【严格 JSON 数组】，每一项包含：
- resource_name：数据集名称
- domain_tag：code
- benchmark_relevance：high / medium / low  
  （基于其对 HumanEval / MBPP / CodeContests / MMLU-Code 等 benchmark 的帮助程度）
- url：HuggingFace datasets 页面链接
- short_reason：一句话说明该数据集主要覆盖的代码能力或任务类型

不要返回任何解释性文字，只输出 JSON。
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
