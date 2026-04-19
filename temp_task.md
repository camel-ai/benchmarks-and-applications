## 帮我

1. 创建一个benchmarks文件夹，一个applications文件夹在根目录

2. 把这些放进benchmarks文件夹

（这个名字可能不准确，因为按照snake case改名了，以原本仓库的名字为主，处理之后告诉我这里的名字和文件夹名的对应关系）

5.1 PopQA Benchmark . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 20
5.2 Web Search Benchmarks . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
5.3 DeepResearch Bench . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 24
5.4 RoboTwin2.0 Benchmark . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 27
5.5 τ2-Bench . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 29
5.6 Terminal Bench . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 30
5.7 GAIA Benchmark . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 31
5.8 M3Bench . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 32
5.9 SWE-Bench . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 33
5.10 MMEBen


3. 把这些放进applications文件夹

（这个名字可能不准确，因为按照snake case改名了，以原本仓库的名字为主，处理之后告诉我这里的名字和文件夹名的对应关系）

6.1 Agent as a Judge . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 36
6.2 AIME Data Synthesis . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 38
6.3 Reasoning Data Distillation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 39
6.4 Autonomous Data Curation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 42
6.5 Collaborative Software Development . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 43
6.6 Long-Form Video Generation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 45
6.7 Scholarly Video Abstract Generation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
6.8 Paper to Poster . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 49
6.9 Paper to Video . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 51
6.10 Simulating Population Decision Dynamics . . . . . . . . . . . . . . . . . . . . . . . . . . . 52
6.11 Customizable Role-Playing . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 55
6.12 One Night Ultimate Werewolf . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 56
6.13 Security Vulnerability Assessment . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 58
6.14 Security Threat Simulation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 60
6.15 Genetic Perturbation Analysis . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 61
6.16 Interactive Medical Consult

4. 更新README.md和README_ZH中关于路径的内容，按照移动后的来

5. 把README.md和README_ZH.md重命名成CONTRIBUTING.md和CONTRIBUTION_ZH.md

6. 写一个新的README.md: 标题是CAMEL: A Framework for Finding the Scaling Laws of Agents,然后在适当的地方写一个contribution小节引用contribution guideline

开头引用assets/intro.pdf，然后把摘要写进去
While research on multi-agent systems has shown their potential to handle increasingly complex tasks,
we aim to provide a research infrastructure for finding the scaling laws of agents, which we hypothesize
emerge from scaling the number of agents, environments, and evolution. Guided by this, we propose
CAMEL , a multi-agent framework built on four core principles: evolvability, scalability, statefulness,
and code-as-prompt. It provides a suite of plug-and-play modular components, with interfaces designed
for both autonomous coding agents and human developers. We empirically evaluate the framework on
30+ benchmarks and applications across several domains, demonstrating its generality and effectiveness. CAMEL is
open-sourced under the Apache-2.0 license and has received over 15,000 stars and 1,700 forks.

然后说一下这个仓库存放了复现所有benchmarks和applications的代码

readme的其他视觉效果，比如

[![Documentation][docs-image]][docs-url]
[![Discord][discord-image]][discord-url]
[![X][x-image]][x-url]
[![Reddit][reddit-image]][reddit-url]
[![Wechat][wechat-image]][wechat-url]
[![Hugging Face][huggingface-image]][huggingface-url]
[![Star][star-image]][star-url]
[![Package License][package-license-image]][package-license-url]
[![PyPI Download][package-download-image]][package-download-url]
[![][join-us-image]][join-us]

[docs-image]: https://img.shields.io/badge/Documentation-EB3ECC
[docs-url]: https://camel-ai.github.io/camel/index
[star-image]: https://img.shields.io/github/stars/camel-ai/camel?label=stars&logo=github&color=brightgreen
[star-url]: https://github.com/camel-ai/camel/stargazers
[package-license-image]: https://img.shields.io/badge/License-Apache_2.0-blue.svg
[package-license-url]: https://github.com/camel-ai/camel/blob/master/licenses/LICENSE
[package-download-image]: https://img.shields.io/pypi/dm/camel-ai

[colab-url]: https://colab.research.google.com/drive/1AzP33O8rnMW__7ocWJhVBXjKziJXPtim?usp=sharing
[colab-image]: https://colab.research.google.com/assets/colab-badge.svg
[huggingface-url]: https://huggingface.co/camel-ai
[huggingface-image]: https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-CAMEL--AI-ffc107?color=ffc107&logoColor=white
[discord-url]: https://discord.camel-ai.org/
[discord-image]: https://img.shields.io/discord/1082486657678311454?logo=discord&labelColor=%20%235462eb&logoColor=%20%23f5f5f5&color=%20%235462eb
[wechat-url]: https://ghli.org/camel/wechat.png
[wechat-image]: https://img.shields.io/badge/WeChat-CamelAIOrg-brightgreen?logo=wechat&logoColor=white
[x-url]: https://x.com/CamelAIOrg
[x-image]: https://img.shields.io/twitter/follow/CamelAIOrg?style=social
[twitter-image]: https://img.shields.io/twitter/follow/CamelAIOrg?style=social&color=brightgreen&logo=twitter
[reddit-url]: https://www.reddit.com/r/CamelAI/
[reddit-image]: https://img.shields.io/reddit/subreddit-subscribers/CamelAI?style=plastic&logo=reddit&label=r%2FCAMEL&labelColor=white
[ambassador-url]: https://www.camel-ai.org/community
[package-download-url]: https://pypi.org/project/camel-ai
[join-us]:https://eigent-ai.notion.site/eigent-ai-careers
[join-us-image]:https://img.shields.io/badge/Join%20Us-yellow?style=plastic
[image-join-us]: https://camel-ai.github.io/camel_asset/graphics/join_us.png

</div>

<div align="center">
    <img src="docs/images/stars.gif" alt="Star">
  </a>
</div>

<br>

都可以从https://github.com/camel-ai/camel/edit/master/README.md搬过来

6. 更新github workflow的自动检测使用的路径。和移动后的相吻合

7. 检查是否有其他路径改变带来的不兼容 向我报告
