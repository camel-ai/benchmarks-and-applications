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
LLM Judge Evaluation System
Use LLM as judge to evaluate AIME problem quality in multiple dimensions
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
from camel.agents import ChatAgent
from camel.messages import BaseMessage
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType
from dotenv import load_dotenv
import sys

# 确保可以导入上级模块
sys.path.append(str(Path(__file__).parent.parent))

# 加载环境变量（.env 可选）
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")


class LLMJudge:
    """LLM评委系统"""

    # 评分标准
    CRITERIA = {
        "clarity": {
            "name": "清晰度 (Clarity)",
            "description": "题目表述是否清晰，是否容易理解",
            "prompt": """
评估这道AIME数学题的清晰度（1-10分）：

题目：
{problem}

评分标准：
- 10分: 表述非常清晰，逻辑严密，易于理解
- 7-9分: 表述清晰，有少量可以改进的地方
- 4-6分: 表述基本清晰，但有些地方不够明确
- 1-3分: 表述混乱，难以理解

请给出分数（1-10）和简短理由（不超过50字）。
格式：分数|理由
""",
        },
        "correctness": {
            "name": "正确性 (Correctness)",
            "description": "题目是否有数学错误，条件是否充分",
            "prompt": """
评估这道AIME数学题的正确性（1-10分）：

题目：
{problem}

答案：{answer}

评分标准：
- 10分: 题目完全正确，条件充分必要，答案唯一
- 7-9分: 题目基本正确，有小瑕疵但不影响解答
- 4-6分: 题目有明显问题（条件不足/过多，答案不唯一等）
- 1-3分: 题目有严重错误，无法解答

请给出分数（1-10）和简短理由（不超过50字）。
格式：分数|理由
""",
        },
        "difficulty": {
            "name": "难度适配 (Difficulty Match)",
            "description": "难度是否符合AIME标准（6-9/15）",
            "prompt": """
评估这道题目的难度是否符合AIME标准（1-10分）：

题目：
{problem}

答案：{answer}

AIME标准：
- AIME题目难度通常在6-9/15范围
- 需要多步推理和深入的数学知识
- 不是简单的计算题，需要巧妙的方法

评分标准：
- 10分: 难度完美匹配AIME标准，需要3-5步推理，有一定技巧性
- 7-9分: 难度基本符合AIME标准，略有偏差
- 4-6分: 难度偏简单（太直接）或偏难（过于复杂）
- 1-3分: 难度严重不匹配AIME标准

请给出分数（1-10）和简短理由（不超过50字）。
格式：分数|理由
""",
        },
        "answer_validity": {
            "name": "答案有效性 (Answer Validity)",
            "description": "答案是否为0-999的整数，是否唯一",
            "prompt": """
评估这道题目的答案有效性（1-10分）：

题目：
{problem}

答案：{answer}

评分标准：
- 10分: 答案是0-999的整数，唯一且正确
- 7-9分: 答案基本符合要求，有小问题
- 4-6分: 答案不在0-999范围，或可能有多个答案
- 1-3分: 答案明显错误或不是整数

请给出分数（1-10）和简短理由（不超过50字）。
格式：分数|理由
""",
        },
        "completeness": {
            "name": "完整性 (Completeness)",
            "description": "题目条件是否完整，是否缺少关键信息",
            "prompt": """
评估这道题目的完整性（1-10分）：

题目：
{problem}

评分标准：
- 10分: 条件完整，信息充分，可以唯一确定答案
- 7-9分: 条件基本完整，有少量冗余或不足
- 4-6分: 缺少关键条件或有过多冗余条件
- 1-3分: 条件严重不足，无法解答

请给出分数（1-10）和简短理由（不超过50字）。
格式：分数|理由
""",
        },
    }

    def __init__(self, model_type: ModelType = None):
        """初始化LLM Judge，使用与 test.py 一致的 AZURE 模型调用方式"""
        # 优先从环境变量读取密钥，未设置则回退到本地测试用密钥（不建议生产使用）
        api_key = os.environ.get("AZURE_OPENAI_API_KEY") or ""
        deployment_name = (
            "gpt-4o"  # 与 test.py 保持一致；如为自定义部署名，请在此处替换
        )
        api_base = "https://eigentairesource.openai.azure.com/"
        api_version = "2024-12-01-preview"

        self.model = ModelFactory.create(
            model_platform=ModelPlatformType.AZURE,
            model_type=deployment_name,
            api_key=api_key,
            url=api_base,
            api_version=api_version,
        )

        self.judge_agent = ChatAgent(
            system_message=BaseMessage.make_assistant_message(
                role_name="AIME Judge",
                content="你是一位专业的数学竞赛评委，擅长评估AIME风格的数学题目质量。",
            ),
            model=self.model,
        )

    def judge_single_problem(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        """评估单个题目"""
        scores = {}
        reasons = {}

        for criterion_key, criterion in self.CRITERIA.items():
            try:
                # 构造prompt（只使用problem和answer）
                prompt = criterion["prompt"].format(
                    problem=problem.get("problem", "N/A"),
                    answer=problem.get("answer", "N/A"),
                )

                # 获取评分
                response = self.judge_agent.step(
                    BaseMessage.make_user_message(role_name="User", content=prompt)
                )

                # 解析响应
                response_text = response.msg.content.strip()

                # 尝试解析 "分数|理由" 格式
                if "|" in response_text:
                    parts = response_text.split("|", 1)
                    score_str = parts[0].strip()
                    reason = parts[1].strip() if len(parts) > 1 else ""
                else:
                    # 尝试提取数字
                    import re

                    numbers = re.findall(r"\d+", response_text)
                    score_str = numbers[0] if numbers else "5"
                    reason = response_text

                # 提取分数
                try:
                    score = float(score_str)
                    score = max(1, min(10, score))  # 限制在1-10范围
                except (TypeError, ValueError):
                    score = 5.0  # 默认分数

                scores[criterion_key] = score
                reasons[criterion_key] = reason

            except Exception as e:
                print(f"⚠️ 评估 {criterion_key} 时出错: {e}")
                scores[criterion_key] = 5.0
                reasons[criterion_key] = f"评估失败: {str(e)}"

        # 计算总分
        total_score = np.mean(list(scores.values()))

        return {
            "problem_id": problem.get("id", "unknown"),
            "scores": scores,
            "reasons": reasons,
            "total_score": total_score,
        }

    def judge_dataset(self, problems: List[Dict[str, Any]]) -> Dict[str, Any]:
        """评估整个数据集"""
        print(f"\n🔍 开始评估 {len(problems)} 个题目...")

        results = []
        for i, problem in enumerate(problems, 1):
            print(f"  评估题目 {i}/{len(problems)}: {problem.get('id', 'unknown')}")
            result = self.judge_single_problem(problem)
            results.append(result)

        # 计算统计信息
        all_scores = {criterion: [] for criterion in self.CRITERIA.keys()}
        all_scores["total"] = []

        for result in results:
            for criterion, score in result["scores"].items():
                all_scores[criterion].append(score)
            all_scores["total"].append(result["total_score"])

        statistics = {}
        for criterion, scores in all_scores.items():
            statistics[criterion] = {
                "mean": np.mean(scores),
                "std": np.std(scores),
                "min": np.min(scores),
                "max": np.max(scores),
                "median": np.median(scores),
            }

        return {
            "results": results,
            "statistics": statistics,
            "num_problems": len(problems),
        }


def load_problems(file_path: str) -> List[Dict[str, Any]]:
    """加载题目数据"""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_judge_results(results: Dict[str, Any], output_file: str):
    """保存评估结果"""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"✅ 评估结果已保存: {output_path}")


def print_judge_summary(results: Dict[str, Any], dataset_name: str = "Dataset"):
    """打印评估摘要"""
    print(f"\n{'='*60}")
    print(f"{dataset_name} LLM Judge 评估结果")
    print(f"{'='*60}")

    stats = results["statistics"]

    print(f"\n📊 评估统计 (共 {results['num_problems']} 个题目)")
    print(f"\n{'维度':<20} {'平均分':<10} {'标准差':<10} {'最小值':<10} {'最大值':<10}")
    print("-" * 60)

    for criterion_key in LLMJudge.CRITERIA.keys():
        criterion_name = LLMJudge.CRITERIA[criterion_key]["name"]
        stat = stats[criterion_key]
        print(
            f"{criterion_name:<20} {stat['mean']:.2f}      {stat['std']:.2f}      {stat['min']:.1f}      {stat['max']:.1f}"
        )

    print("-" * 60)
    total_stat = stats["total"]
    print(
        f"{'总分':<20} {total_stat['mean']:.2f}      {total_stat['std']:.2f}      {total_stat['min']:.1f}      {total_stat['max']:.1f}"
    )

    print(f"\n{'='*60}")


def evaluate_all_datasets(
    generated_path: Path, aime_2024_path: Path, aime_2025_path: Path
) -> Dict[str, Any]:
    """
    评估所有3个数据集: Generated, AIME 2024, AIME 2025

    Args:
        generated_path: 生成数据集路径
        aime_2024_path: AIME 2024数据集路径
        aime_2025_path: AIME 2025数据集路径

    Returns:
        包含所有评估结果的字典
    """
    print("\n" + "=" * 80)
    print("LLM Judge: 评估3个数据集")
    print("=" * 80)

    # 创建Judge
    judge = LLMJudge()

    # 评估Generated数据集
    print("\n📊 评估 Generated Dataset...")
    generated_problems = load_problems(str(generated_path))
    generated_results = judge.judge_dataset(generated_problems)
    print_judge_summary(generated_results, "Generated Dataset")

    # 评估AIME 2024
    print("\n📊 评估 AIME 2024...")
    aime_2024_problems = load_problems(str(aime_2024_path))
    aime_2024_results = judge.judge_dataset(aime_2024_problems)
    print_judge_summary(aime_2024_results, "AIME 2024")

    # 评估AIME 2025
    print("\n📊 评估 AIME 2025...")
    aime_2025_problems = load_problems(str(aime_2025_path))
    aime_2025_results = judge.judge_dataset(aime_2025_problems)
    print_judge_summary(aime_2025_results, "AIME 2025")

    # 汇总结果
    all_results = {
        "generated": generated_results,
        "aime_2024": aime_2024_results,
        "aime_2025": aime_2025_results,
        "comparison": {
            "generated_avg": generated_results["statistics"]["total"]["mean"],
            "aime_2024_avg": aime_2024_results["statistics"]["total"]["mean"],
            "aime_2025_avg": aime_2025_results["statistics"]["total"]["mean"],
        },
    }

    # 保存结果
    output_path = Path("evaluation/llm_judge_all_results.json")
    save_judge_results(all_results, str(output_path))

    # 打印对比
    print("\n" + "=" * 80)
    print("📊 对比结果")
    print("=" * 80)
    print(f"\n{'数据集':<20} {'平均分':<10} {'标准差':<10}")
    print("-" * 40)
    print(
        f"{'Generated':<20} {all_results['comparison']['generated_avg']:.2f}      {generated_results['statistics']['total']['std']:.2f}"
    )
    print(
        f"{'AIME 2024':<20} {all_results['comparison']['aime_2024_avg']:.2f}      {aime_2024_results['statistics']['total']['std']:.2f}"
    )
    print(
        f"{'AIME 2025':<20} {all_results['comparison']['aime_2025_avg']:.2f}      {aime_2025_results['statistics']['total']['std']:.2f}"
    )
    print()

    return {"output_path": output_path, "results": all_results}


def main():
    """主函数"""
    print("\n🎯 LLM Judge 评估系统")

    # 加载生成的数据
    generated_file = "output/stage4_improved/improved_problems.json"

    if not Path(generated_file).exists():
        print(f"❌ 找不到文件: {generated_file}")
        print("请先运行: python run_full_pipeline.py")
        return

    problems = load_problems(generated_file)

    # 创建Judge
    judge = LLMJudge()

    # 评估数据集
    results = judge.judge_dataset(problems)

    # 保存结果
    save_judge_results(results, "evaluation/llm_judge_results.json")

    # 打印摘要
    print_judge_summary(results, "Generated Dataset")

    print("\n✅ 评估完成！")


if __name__ == "__main__":
    main()
