# 贡献指南

本仓库用于存放 CAMEL 框架论文中各类基准测试与应用的代码。本文档介绍如何贡献一个新的 use case。

## 文件夹组织结构

仓库分为两个顶层目录：

- `benchmarks/` — 存放所有基准测试 use case（论文第 5 节）。
- `applications/` — 存放所有应用 use case（论文第 6 节）。

每个 use case 文件夹应放入对应的顶层目录下，并以论文中对应章节的标题命名，采用 snake_case 命名法。请参考 Overleaf 上最新渲染的 `CAMEL_camel-ai.tex` 确认准确的 use case 名称。

例如，"popQA Benchmark" 对应的文件夹路径应为 `benchmarks/popqa_benchmark`，"Agent as a Judge" 对应的文件夹路径应为 `applications/agent_as_a_judge`。

如果你的小节包含多个基准测试，请仍然以论文章节为单位组织文件夹——每个章节严格对应一个文件夹，文件夹内部可以根据自己的代码结构自由组织。（例如，"Web Search Benchmarks" 章节包含多个基准测试，但它们都应放在同一个 `benchmarks/web_search_benchmarks` 文件夹下。）

## 文件夹大小限制与数据管理规范

- **每个 use case 文件夹总大小不得超过 10 MB。** 提交前请检查文件夹大小（`du -sh your_folder/`）。
- **禁止将数据集或大文件直接提交到本仓库。** 请将数据上传至你自己的 Hugging Face 账号（参考 [Hugging Face Datasets 指南](https://huggingface.co/docs/datasets/)），并在 use case 的 `README.md` 中分享链接。
- 大型二进制文件（PDF、图片、模型权重等）也应托管在外部，并在 README 中提供链接。

## Use Case 文件夹内容要求

1. **【必须】** 提供一个声明 Python 版本和依赖项的文件，如 `pyproject.toml`（推荐）、`requirements.txt`、`environment.yaml` 等。

(如果你们的实现的核心代码已经包装成了pip package，则不需要把源码放进来，只需要声明为依赖即可)

2. **【必须】** 提供一个 `README.md` 文件，详细描述你的 use case，包括：
   - use case 的简要介绍。
   - 逐步的安装与运行指南，引导读者完整复现你的实验：
     - **（必须）** 从 `git clone` 开始引导。由于本仓库较大，**（推荐）** 提供只克隆当前 benchmark 代码的命令（例如使用 sparse checkout）。
     - 如果实验需要特定数据集，请在 README 中列出所有数据集并提供下载链接。
     - 请确保你已亲自从零开始测试过——按照你的 README 指引，能够完整复现实验与结果。
3. **【可选】** 如果实验需要配置环境变量或 API Key，请提供 `.env.example` 文件，列出所有需要配置的变量及示例值。

**注：我们在仓库根目录提供了 [`example_benchmark`](./example_benchmark) 文件夹作为参考模板。请在搭建自己的 use case 文件夹时参照其结构和 README。**（每个新的 benchmark 或 application 文件夹应放入对应的 `benchmarks/` 或 `applications/` 目录下，不要放在 `example_benchmark` 文件夹里面。）

## 提交规范

### 提交前格式化代码
我们配置了 pre-commit hooks 来规范代码格式。请在提交前确保代码通过所有检查：

```bash
pip install pre-commit

pre-commit install

pre-commit run
```

以上命令会检查代码是否符合规范，并自动修复格式问题。

### 提交代码
每个 use case 应在独立分支上开发（例如 `feat/add_popqa_benchmark`）。代码完成后，创建 Pull Request 并将 `echo-yiyiyi`（Ziyi Yang）指定为 reviewer。她会审核代码结构是否符合要求，不通过会留下评论，通过则直接合并。

请在请求 review 之前，确保已完成 Pull Request 模板中的所有 checklist 项。

如果 reviewer 要求修改，请尽快处理。修改完成后，前往对应 Pull Request → Reviewers → 点击 "Re-request review" 通知 Ziyi 再次审核。
