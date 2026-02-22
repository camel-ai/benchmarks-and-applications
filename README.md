# camel-use-cases
Code for various benchmarks and applications in the CAMEL framework paper.

# Contrubution Guidelines

## 文件夹组织

为了保持统一，我修改了每个use case的名字，请大家参考最新overleaf-渲染CAMEL_camel-ai.tex看到的use case名字，根据snake case命名法作为你的use case的文件夹名，方便论文的读者找到源码。

比如在论文中 popQA Benchmark的文件夹名应该是 popqa_benchmark。Agent as a Judge的文件夹名应该是 agent_as_judge。

如果你的subsection包含多个benchmark,请依然根据文章中的章节来区分不同的use case，即一个章节严格对应一个文件夹，但是你可以在里面根据自己的代码结构组织文件。（比如web search benchmarks包含多个benchmark，但是它们都属于web search这个章节，所以应该放在同一个文件夹下）

# Inside your use case folder/repo

1. [必须]一个如何描述依赖的文件是必须的，比如pyproject.toml（recommended）,requirements.txt, etc.
2. [必须]README.md 文件是必须的，用于描述你的use case的详细信息，包括：
   - 你的use case的简要描述
   - Step by step 的安装和运行指南，detailedly指导读者如何复现你的实验
        - （必须）从git clone 开始指导读者，（推荐）考虑到仓库很大，推荐给出让读者可以只clone这一个benchmark的代码的命令。
        - 如果需要使用特定的数据集，请在README.md文件中列出所有需要的数据集，并给出下载链接。
        - 确保自己测试过从零开始，按照你的README.md文件的指导，可以完全复现你的实验和结果。
3. [可选]如果你的实验需要配置环境变量，请在.env.example文件中列出所有需要配置的环境变量并给出示例




# 提交policy

## 在commit之前，Formatting
我们配置了pre-commit hooks，请确保自己的代码符合pre-commit hooks的要求。运行`pre-commit run --all-files`可以检查自己的代码是否符合要求并自动修复。

## 提交代码
每个use case的代码应该创建一个自己的分支（比如`feat/add_popqa_benchmark`），提交时创建一个pull request，并assign reviewer为`echo-yiyiyi`（Ziyi Yang）.她会审核代码结构是否符合要求，并留comment（如果不通过）或者merge（如果通过）。

如果 reviewer 认为代码结构不符合要求，请根据 reviewer 的建议尽快进行修改，提交代码后request ziyi再次review。

