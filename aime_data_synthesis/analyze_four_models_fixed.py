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
"""
修复并优化四模型分析脚本
1. 去掉 (ModelScope) 后缀
2. 不区分有解/无解题目
3. 使用准确的Pass@k统计
"""

import json
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path

# 设置论文级别的图表样式 - 超大字体版
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.size"] = 18  # 基础字体 14 -> 18
matplotlib.rcParams["axes.labelsize"] = 20  # 轴标签 16 -> 20
matplotlib.rcParams["axes.titlesize"] = 22  # 标题 18 -> 22
matplotlib.rcParams["xtick.labelsize"] = 18  # X轴刻度 14 -> 18
matplotlib.rcParams["ytick.labelsize"] = 18  # Y轴刻度 14 -> 18
matplotlib.rcParams["legend.fontsize"] = 18  # 图例 14 -> 18
matplotlib.rcParams["figure.titlesize"] = 24  # 图表标题 18 -> 24


def load_results(file_path: str) -> dict:
    """加载评估结果JSON文件"""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_model_stats(data: dict, clean_name: str = None) -> dict:
    """提取模型统计信息"""
    metadata = data.get("metadata", {})
    results = data.get("results", [])

    # 清理模型名称
    if clean_name:
        model_name = clean_name
    else:
        model_name = metadata.get(
            "model_display_name", metadata.get("model", "Unknown")
        )
        # 去掉 (ModelScope) 后缀
        model_name = model_name.replace(" (ModelScope)", "").replace("(ModelScope)", "")

    # 直接从results统计Pass@k
    total_problems = len(results)
    pass_at_1_count = sum(1 for r in results if r.get("pass@1"))
    pass_at_3_count = sum(1 for r in results if r.get("pass@3"))
    pass_at_10_count = sum(1 for r in results if r.get("pass@10"))

    return {
        "model_name": model_name,
        "total_problems": total_problems,
        "pass@1": pass_at_1_count / total_problems if total_problems > 0 else 0.0,
        "pass@3": pass_at_3_count / total_problems if total_problems > 0 else 0.0,
        "pass@10": pass_at_10_count / total_problems if total_problems > 0 else 0.0,
        "pass@1_count": pass_at_1_count,
        "pass@3_count": pass_at_3_count,
        "pass@10_count": pass_at_10_count,
    }


# def plot_models_comparison(stats_list: list, output_path: str = 'four_models_comparison.pdf'):
#     """生成模型对比图（论文版）- 不区分题目类型"""
#     fig, ax = plt.subplots(1, 1, figsize=(10, 5))

#     models = [s['model_name'] for s in stats_list]
#     x = np.arange(len(models))
#     width = 0.25

#     # Pass@k对比
#     pass1 = [s['pass@1'] for s in stats_list]
#     pass3 = [s['pass@3'] for s in stats_list]
#     pass10 = [s['pass@10'] for s in stats_list]

#     bars1 = ax.bar(x - width, pass1, width, label='Pass@1',
#                    color='#3498db', edgecolor='black', linewidth=0.5)
#     bars2 = ax.bar(x, pass3, width, label='Pass@3',
#                    color='#2ecc71', edgecolor='black', linewidth=0.5)
#     bars3 = ax.bar(x + width, pass10, width, label='Pass@10',
#                    color='#e74c3c', edgecolor='black', linewidth=0.5)

#     # 添加数值标签
#     for bars in [bars1, bars2, bars3]:
#         for bar in bars:
#             height = bar.get_height()
#             if height > 0:
#                 ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
#                         f'{height:.1%}',
#                         ha='center', va='bottom', fontsize=10, fontweight='bold')

#     ax.set_ylabel('Pass Rate', fontweight='bold', fontsize=13)
#     # ax.set_title('Pass@k Performance on Generated AIME Problems',
#     #              fontweight='bold', fontsize=14)
#     ax.set_xticks(x)
#     ax.set_xticklabels(models, fontsize=12)
#     ax.legend(loc='upper left', frameon=True, fontsize=11)
#     ax.set_ylim(0, max(max(pass1), max(pass3), max(pass10)) * 1.25)
#     ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
#     ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)

#     plt.tight_layout()
#     plt.savefig(output_path, dpi=300, bbox_inches='tight')
#     print(f"✓ 图表已保存: {output_path}")
#     plt.close()


def plot_models_comparison(
    stats_list: list, output_path: str = "four_models_comparison.pdf"
):
    """生成模型对比图（论文版）- 超大字体 + 新配色"""
    # 调整画布大小以容纳更大的字体
    fig, ax = plt.subplots(1, 1, figsize=(14, 7))

    models = [s["model_name"] for s in stats_list]
    x = np.arange(len(models))
    width = 0.18  # 更细的柱形图

    # Pass@k对比
    pass1 = [s["pass@1"] for s in stats_list]
    pass3 = [s["pass@3"] for s in stats_list]
    pass10 = [s["pass@10"] for s in stats_list]

    # --- 浅色配色方案 ---
    color_blue = "#7EB6FF"  # Pass@1 浅蓝
    color_green = "#6FD68E"  # Pass@3 浅绿
    color_red = "#FF8B8B"  # Pass@10 浅红

    bars1 = ax.bar(
        x - width,
        pass1,
        width,
        label="Pass@1",
        color=color_blue,
        edgecolor="black",
        linewidth=0.5,
    )
    bars2 = ax.bar(
        x,
        pass3,
        width,
        label="Pass@3",
        color=color_green,
        edgecolor="black",
        linewidth=0.5,
    )
    bars3 = ax.bar(
        x + width,
        pass10,
        width,
        label="Pass@10",
        color=color_red,
        edgecolor="black",
        linewidth=0.5,
    )

    # 添加数值标签 (字体放大到 16, 加粗)
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.01,
                    f"{height:.1%}",
                    ha="center",
                    va="bottom",
                    fontsize=16,
                    fontweight="bold",
                )

    # 标签字体进一步放大
    ax.set_ylabel("Pass Rate", fontweight="bold", fontsize=22)

    ax.set_xticks(x)
    # X轴模型名称字体
    ax.set_xticklabels(models, fontsize=18)

    # 图例字体放大
    ax.legend(loc="upper left", frameon=True, fontsize=18)

    ax.set_ylim(0, max(max(pass1), max(pass3), max(pass10)) * 1.25)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    # Y轴刻度字体大小控制（虽然全局设置了，这里双重保险）
    ax.tick_params(axis="y", labelsize=18)

    ax.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ 图表已保存: {output_path}")
    plt.close()


def generate_latex_table(stats_list: list, output_path: str = "four_models_table.tex"):
    """生成LaTeX表格（不区分题目类型）"""
    latex = r"""\begin{table}[htbp]
\centering
\caption{Pass@k Performance on Generated AIME-Style Problems}
\label{tab:pass_at_k_comparison}
\begin{tabular}{lcccc}
\toprule
\textbf{Model} & \textbf{Total Problems} & \textbf{Pass@1} & \textbf{Pass@3} & \textbf{Pass@10} \\
\midrule
"""

    for stats in stats_list:
        model_name = stats["model_name"].replace("_", "\\_")
        latex += f"{model_name} & {stats['total_problems']} & {stats['pass@1']:.1%} & {stats['pass@3']:.1%} & {stats['pass@10']:.1%} \\\\\n"

    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(latex)

    print(f"✓ LaTeX表格已保存: {output_path}")
    print("\n可以直接复制到论文中:")
    print(latex)


def print_summary_statistics(stats_list: list):
    """打印摘要统计"""
    print("\n" + "=" * 80)
    print("四模型Pass@k评估结果摘要（修正版）")
    print("=" * 80)
    print(f"\n{'Model':<25} {'Total':>7} {'Pass@1':>12} {'Pass@3':>12} {'Pass@10':>12}")
    print("-" * 80)
    for stats in stats_list:
        print(
            f"{stats['model_name']:<25} {stats['total_problems']:>7} "
            f"{stats['pass@1']:>12.1%} {stats['pass@3']:>12.1%} {stats['pass@10']:>12.1%}"
        )

    print("\n" + "=" * 80)
    print("详细计数")
    print("=" * 80)
    print(f"\n{'Model':<25} {'Pass@1':>15} {'Pass@3':>15} {'Pass@10':>15}")
    print("-" * 80)
    for stats in stats_list:
        print(
            f"{stats['model_name']:<25} "
            f"{stats['pass@1_count']}/{stats['total_problems']:>15} "
            f"{stats['pass@3_count']}/{stats['total_problems']:>15} "
            f"{stats['pass@10_count']}/{stats['total_problems']:>15}"
        )


def main():
    """主函数"""
    # 四个模型的结果文件和清理后的名称
    result_files = [
        ("GPT-4o_pass_at_k_results_20251212_011758.json", "GPT-4o"),
        ("qwen2.5-32b_pass_at_k_results_20251218_022201.json", "Qwen2.5-32B-Instruct"),
        ("qwen3-32b_pass_at_k_results_20251212_202832.json", "Qwen3-32B"),
        ("qwq-32b_pass_at_k_results.json", "QwQ-32B-Preview"),
    ]

    print("正在加载四个模型的评估结果...")
    stats_list = []

    for file_path, clean_name in result_files:
        if not Path(file_path).exists():
            print(f"❌ 文件不存在: {file_path}")
            continue

        data = load_results(file_path)
        stats = extract_model_stats(data, clean_name)
        stats_list.append(stats)
        print(
            f"✓ {clean_name}: {stats['pass@10_count']}/{stats['total_problems']} Pass@10"
        )

    if len(stats_list) < 2:
        print("❌ 至少需要2个模型的结果文件")
        return

    # 打印摘要
    print_summary_statistics(stats_list)

    # 创建输出目录
    output_dir = Path("imgs/dataGeneration")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 生成图表
    plot_models_comparison(stats_list, str(output_dir / "four_models_pass_at_k.pdf"))

    # 生成LaTeX表格
    generate_latex_table(stats_list, "four_models_table.tex")

    print("\n" + "=" * 80)
    print("完成！所有图表和表格已生成（修正版）")
    print("=" * 80)


if __name__ == "__main__":
    main()
