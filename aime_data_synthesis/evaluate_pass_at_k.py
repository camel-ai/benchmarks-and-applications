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
AIME 数学题 Pass@k 评估脚本
使用 CAMEL ChatAgent 对每道题生成多次解答，计算 Pass@3 和 Pass@10
支持多模型：GPT-4o (Azure), DeepSeek-R1-Distill-Qwen-32B, QwQ-32B (ModelScope)
"""

import json
import re
import time
import os
from datetime import datetime

from camel.agents import ChatAgent
from camel.messages import BaseMessage
from camel.models import ModelFactory
from camel.types import ModelPlatformType

from dotenv import load_dotenv

# 加载环境变量
load_dotenv(dotenv_path=".env")

# ==================== 模型配置 ====================
# Azure GPT-4o 配置
AZURE_API_KEY = os.getenv(
    "AZURE_API_KEY",
    "9uKNtiZhmZ4sv7zLnSlotomFZKm7duybxVE1chhsPS9TQC3pVmoAJQQJ99BKACYeBjFXJ3w3AAABACOG1TNH",
)
AZURE_API_URL = "https://eigentairesource.openai.azure.com/"
AZURE_API_VERSION = "2024-12-01-preview"

# ModelScope API 配置
MODELSCOPE_API_KEY = os.getenv(
    "MODELSCOPE_SDK_TOKEN", "ms-df6198ff-8eb1-4487-a4a7-df5a576f2aab"
)
MODELSCOPE_API_URL = "https://api-inference.modelscope.cn/v1/"

# 支持的模型配置
MODEL_CONFIGS = {
    "gpt-4o": {
        "platform": ModelPlatformType.AZURE,
        "model_type": "gpt-4o",
        "api_key": AZURE_API_KEY,
        "url": AZURE_API_URL,
        "api_version": AZURE_API_VERSION,
        "display_name": "GPT-4o (Azure)",
        "model_config_dict": {
            "max_tokens": 4096,
            "temperature": 0.7,
        },
    },
    "qwen2.5-32b": {
        "platform": ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        "model_type": "Qwen/Qwen2.5-32B-Instruct",
        "api_key": MODELSCOPE_API_KEY,
        "url": MODELSCOPE_API_URL,
        "display_name": "Qwen2.5-32B-Instruct (ModelScope)",
        "model_config_dict": {
            "max_tokens": 4096,
            "temperature": 0.7,
        },
    },
    "qwen3-32b": {
        "platform": ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        "model_type": "Qwen/Qwen3-32B",
        "api_key": MODELSCOPE_API_KEY,
        "url": MODELSCOPE_API_URL,
        "display_name": "Qwen3-32B (ModelScope)",
        "model_config_dict": {
            "max_tokens": 16384,
            "temperature": 0.7,
            "extra_body": {"enable_thinking": False},  # Qwen3 需要此参数
        },
    },
    "qwq-32b": {
        "platform": ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        "model_type": "Qwen/QwQ-32B-Preview",
        "api_key": MODELSCOPE_API_KEY,
        "url": MODELSCOPE_API_URL,
        "display_name": "QwQ-32B-Preview (ModelScope)",
        "model_config_dict": {
            "max_tokens": 8192,  # QwQ是推理模型，可能需要较长输出
            "temperature": 0.7,
        },
    },
}


def create_model(model_name: str):
    """根据模型名称创建对应的模型实例"""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"不支持的模型: {model_name}，可选: {list(MODEL_CONFIGS.keys())}"
        )

    config = MODEL_CONFIGS[model_name]

    # 构建参数
    kwargs = {
        "model_platform": config["platform"],
        "model_type": config["model_type"],
        "api_key": config["api_key"],
        "url": config["url"],
        "model_config_dict": config["model_config_dict"],
    }

    # Azure 需要额外的 api_version
    if "api_version" in config:
        kwargs["api_version"] = config["api_version"]

    return ModelFactory.create(**kwargs)


def create_judge_model():
    """创建用于 Judge 的模型（始终使用 GPT-4o）"""
    config = MODEL_CONFIGS["gpt-4o"]
    return ModelFactory.create(
        model_platform=config["platform"],
        model_type=config["model_type"],
        api_key=config["api_key"],
        url=config["url"],
        api_version=config["api_version"],
        model_config_dict={
            "max_tokens": 2048,
            "temperature": 0.0,  # Judge 使用确定性输出
        },
    )


# 系统提示词 - 增加无解题目的处理
SYSTEM_PROMPT = """You are an expert mathematician specializing in competition mathematics, particularly AIME (American Invitational Mathematics Examination) problems.

Your task is to solve the given math problem with a detailed, step-by-step solution.

Requirements:
1. Provide a clear, rigorous, and well-organized solution
2. Show all mathematical work and reasoning
3. Use proper mathematical notation with LaTeX formatting
4. The final answer MUST be enclosed in \\boxed{} format
5. For AIME problems, the answer should typically be a non-negative integer from 0 to 999
6. Double-check your calculations before providing the final answer
7. IMPORTANT: Some problems may have NO SOLUTION or be mathematically impossible.
   If you determine that the problem has no valid solution, clearly state this and use \\boxed{NO_SOLUTION}

Please solve the problem carefully and accurately."""


def extract_boxed_answer(solution_text: str) -> str | None:
    """从解题过程中提取 \\boxed{} 中的答案"""
    # 匹配 \boxed{...} 格式，支持更多内容类型
    patterns = [
        r"\\boxed\{([^{}]+)\}",  # 通用匹配
        r"boxed\{([^{}]+)\}",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, solution_text)
        if matches:
            # 取最后一个匹配的答案
            answer = matches[-1].strip()
            return answer

    return None


def normalize_answer(answer: str) -> str:
    """标准化答案格式以便比较"""
    if answer is None:
        return ""

    answer = str(answer).strip().upper()

    # 处理无解标记
    no_solution_variants = [
        "NO_SOLUTION",
        "NO SOLUTION",
        "NOSOLUTION",
        "无解",
        "此题无解",
        "IMPOSSIBLE",
        "UNDEFINED",
    ]
    for variant in no_solution_variants:
        if variant in answer:
            return "NO_SOLUTION"

    # 移除多余空格
    answer = re.sub(r"\s+", "", answer)

    return answer


def compare_answers(generated: str, correct: str) -> bool:
    """比较生成的答案与正确答案是否匹配"""
    gen_norm = normalize_answer(generated)
    correct_norm = normalize_answer(correct)

    if gen_norm == correct_norm:
        return True

    # 尝试数值比较（支持分数形式）
    try:
        # 处理分数形式（如 24/5）
        def eval_number(s: str) -> float:
            s = (
                s.replace("*", "")
                .replace("π", str(3.141592653589793))
                .replace("PI", str(3.141592653589793))
            )
            # 如果包含除法，直接求值
            if "/" in s:
                parts = s.split("/")
                if len(parts) == 2:
                    return float(parts[0]) / float(parts[1])
            return float(s)

        gen_num = eval_number(gen_norm)
        correct_num = eval_number(correct_norm)
        if abs(gen_num - correct_num) < 1e-6:
            return True
    except (ValueError, TypeError, ZeroDivisionError):
        pass

    # 对于数学表达式，进行简单的字符串匹配
    gen_simplified = re.sub(r"[^a-zA-Z0-9+\-*/()]", "", gen_norm.lower())
    correct_simplified = re.sub(r"[^a-zA-Z0-9+\-*/()]", "", correct_norm.lower())

    return gen_simplified == correct_simplified


# 无解题目的ID列表
NO_SOLUTION_PROBLEM_IDS = {8, 10, 12, 13, 27}

# Judge 系统提示词
JUDGE_SYSTEM_PROMPT = """You are an expert mathematics competition judge. Your task is to evaluate whether a solution correctly identifies that a problem has NO SOLUTION.

You must carefully analyze:
1. Whether the solver correctly identified that the problem has no valid solution
2. Whether the reasoning for concluding "no solution" is mathematically sound
3. Whether the solver properly explained why no solution exists

Return your evaluation in the following JSON format:
{
    "is_correct": true/false,
    "process_quality": "excellent/good/fair/poor",
    "reasoning": "Brief explanation of your judgment"
}

Be strict but fair. The solver must demonstrate clear understanding of why the problem has no solution."""


def solve_problem_once(
    problem_text: str, model, max_retries: int = 3
) -> tuple[str, str | None]:
    """使用 ChatAgent 解决数学问题一次，返回 (solution_text, extracted_answer)"""
    for attempt in range(max_retries):
        try:
            agent = ChatAgent(
                system_message=SYSTEM_PROMPT,
                model=model,
            )

            user_message = BaseMessage.make_user_message(
                role_name="User",
                content=f"Please solve the following AIME-style mathematics problem:\n\n{problem_text}",
            )

            response = agent.step(user_message)
            solution_text = response.msgs[0].content if response.msgs else ""
            extracted_answer = extract_boxed_answer(solution_text)

            return solution_text, extracted_answer

        except Exception as e:
            print(f"    尝试 {attempt + 1}/{max_retries} 失败: {e}")
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"    等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
            else:
                return "", None

    return "", None


def judge_no_solution(
    problem_text: str, solution_text: str, judge_model, max_retries: int = 3
) -> dict:
    """使用 LLM 评判无解题目的解答是否正确（始终使用 GPT-4o 作为 Judge）"""
    judge_prompt = f"""Please evaluate the following solution to a mathematics problem that has NO SOLUTION.

【Problem】
{problem_text}

【Solution Provided】
{solution_text}

【Expected Conclusion】
This problem has NO SOLUTION (it is mathematically impossible or the conditions cannot be satisfied).

Please evaluate whether the solver correctly identified that this problem has no solution and whether their reasoning is sound."""

    for attempt in range(max_retries):
        try:
            agent = ChatAgent(
                system_message=JUDGE_SYSTEM_PROMPT,
                model=judge_model,
            )

            user_message = BaseMessage.make_user_message(
                role_name="Judge", content=judge_prompt
            )

            response = agent.step(user_message)
            judge_response = response.msgs[0].content if response.msgs else ""

            # 尝试解析 JSON 响应
            result = parse_judge_response(judge_response)
            result["raw_response"] = judge_response
            return result

        except Exception as e:
            print(f"    Judge 尝试 {attempt + 1}/{max_retries} 失败: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)
            else:
                return {
                    "is_correct": False,
                    "process_quality": "error",
                    "reasoning": f"Judge evaluation failed: {e}",
                    "raw_response": "",
                }

    return {
        "is_correct": False,
        "process_quality": "error",
        "reasoning": "Judge evaluation failed after all retries",
        "raw_response": "",
    }


def parse_judge_response(response: str) -> dict:
    """解析 Judge 的 JSON 响应"""
    # 方法1：尝试找到完整的 JSON 对象（从第一个 { 到最后一个 }）
    start_idx = response.find("{")
    end_idx = response.rfind("}")

    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        json_str = response[start_idx : end_idx + 1]
        try:
            result = json.loads(json_str)
            return {
                "is_correct": result.get("is_correct", False),
                "process_quality": result.get("process_quality", "unknown"),
                "reasoning": result.get("reasoning", ""),
            }
        except json.JSONDecodeError:
            pass

    # 方法2：尝试用正则表达式提取各个字段
    is_correct = False
    process_quality = "unknown"
    reasoning = ""

    # 提取 is_correct
    is_correct_match = re.search(
        r'"is_correct"\s*:\s*(true|false)', response, re.IGNORECASE
    )
    if is_correct_match:
        is_correct = is_correct_match.group(1).lower() == "true"

    # 提取 process_quality
    quality_match = re.search(r'"process_quality"\s*:\s*"([^"]*)"', response)
    if quality_match:
        process_quality = quality_match.group(1)

    # 提取 reasoning
    reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]*(?:\\.[^"]*)*)"', response)
    if reasoning_match:
        reasoning = reasoning_match.group(1)

    return {
        "is_correct": is_correct,
        "process_quality": process_quality,
        "reasoning": reasoning if reasoning else "Parsed from text response",
    }


def evaluate_single_problem(
    problem: dict, model, judge_model, num_samples: int = 10, delay: float = 2.0
) -> dict:
    """对单个问题进行多次采样评估"""
    problem_id = problem["id"]
    problem_text = problem["problem"]
    correct_answer = problem["correct_answer"]
    is_no_solution_problem = problem_id in NO_SOLUTION_PROBLEM_IDS

    print(f"\n[ID {problem_id}] 正在评估...")
    print(f"  题目: {problem_text[:80]}...")
    print(f"  正确答案: {correct_answer}")
    if is_no_solution_problem:
        print("  ⚠️ 这是无解题目，将使用 Judge 评审")

    samples = []
    correct_count = 0

    for i in range(num_samples):
        print(f"  采样 {i+1}/{num_samples}...", end=" ")

        solution, answer = solve_problem_once(problem_text, model)

        # 检查是否生成失败（空solution）
        if not solution or len(solution.strip()) == 0:
            print("✗ 生成失败（空内容）")
            samples.append(
                {
                    "sample_index": i + 1,
                    "extracted_answer": None,
                    "is_correct": False,
                    "solution_length": 0,
                    "solution_text": "",
                    "generation_failed": True,
                }
            )
            # 失败后稍微等一下再继续
            if i < num_samples - 1:
                time.sleep(delay * 2)
            continue

        # 根据题目类型决定评判方式
        if is_no_solution_problem:
            # 无解题目：使用 Judge 评审
            print(f"答案: {answer}, 调用Judge评审...", end=" ")
            judge_result = judge_no_solution(problem_text, solution, judge_model)
            is_correct = judge_result.get("is_correct", False)

            if is_correct:
                correct_count += 1
                print(f"✓ Judge判定正确 ({judge_result.get('process_quality', 'N/A')})")
            else:
                print(f"✗ Judge判定错误: {judge_result.get('reasoning', '')[:50]}...")

            samples.append(
                {
                    "sample_index": i + 1,
                    "extracted_answer": answer,
                    "is_correct": is_correct,
                    "solution_length": len(solution),
                    "solution_text": solution,  # 保存完整解答用于审核
                    "judge_result": judge_result,
                    "generation_failed": False,
                }
            )
        else:
            # 有确定答案的题目：直接比较答案
            is_correct = compare_answers(answer or "", correct_answer)

            if is_correct:
                correct_count += 1
                print(f"✓ {answer}")
            else:
                print(f"✗ {answer} (预期: {correct_answer})")

            samples.append(
                {
                    "sample_index": i + 1,
                    "extracted_answer": answer,
                    "is_correct": is_correct,
                    "solution_length": len(solution),
                }
            )

        if i < num_samples - 1:
            time.sleep(delay)

    # 计算 pass@k
    # 只有当采样数 >= k 时才计算 pass@k，否则标记为 None
    pass_at_1 = samples[0]["is_correct"] if len(samples) >= 1 else None
    pass_at_3 = any(s["is_correct"] for s in samples[:3]) if len(samples) >= 3 else None
    pass_at_10 = (
        any(s["is_correct"] for s in samples[:10]) if len(samples) >= 10 else None
    )

    result = {
        "id": problem_id,
        "correct_answer": correct_answer,
        "is_no_solution_problem": is_no_solution_problem,
        "correct_count": correct_count,
        "total_samples": num_samples,
        "pass@1": pass_at_1,
        "pass@3": pass_at_3,
        "pass@10": pass_at_10,
        "samples": samples,
    }

    # 打印结果
    pass3_str = str(pass_at_3) if pass_at_3 is not None else "N/A (需要>=3次采样)"
    pass10_str = str(pass_at_10) if pass_at_10 is not None else "N/A (需要>=10次采样)"
    print(
        f"  结果: {correct_count}/{num_samples} 正确, pass@3={pass3_str}, pass@10={pass10_str}"
    )

    return result


def run_evaluation(
    model_name: str = "gpt-4o",
    ground_truth_file: str = "ground_truth.json",
    output_file: str = None,
    num_samples: int = 10,
    delay: float = 2.0,
    problem_ids: list[int] | None = None,
    resume: bool = False,
):
    """运行完整的 Pass@k 评估

    Args:
        model_name: 模型名称
        ground_truth_file: 题目文件路径
        output_file: 输出文件路径
        num_samples: 每题采样次数
        delay: API调用间隔（秒）
        problem_ids: 指定评估的题目ID列表
        resume: 是否从已有结果文件中断点续传（默认：False）
    """

    # 获取模型配置
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"不支持的模型: {model_name}，可选: {list(MODEL_CONFIGS.keys())}"
        )

    model_config = MODEL_CONFIGS[model_name]
    model_display_name = model_config["display_name"]

    # 创建模型实例
    print(f"正在初始化模型: {model_display_name}...")
    model = create_model(model_name)

    # 创建 Judge 模型（始终使用 GPT-4o）
    print("正在初始化 Judge 模型: GPT-4o (Azure)...")
    judge_model = create_judge_model()

    # 默认输出文件名按模型命名
    if output_file is None:
        output_file = f"{model_name}_pass_at_k_results.json"

    # 读取 ground truth
    with open(ground_truth_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    problems = data.get("ground_truth", [])

    # 如果指定了特定问题ID，则只评估这些问题
    if problem_ids:
        problems = [p for p in problems if p["id"] in problem_ids]

    # 断点续传：加载已完成的结果
    completed_ids = set()
    total_problems = len(problems)
    if resume:
        results, completed_ids = load_existing_results(output_file)
        print(f"\n🔄 断点续传模式：已加载 {len(results)} 个已完成题目")
        if completed_ids:
            print(f"   已完成的题目ID: {sorted(completed_ids)}")
    else:
        results = []
        print("\n🆕 全新开始模式")

    # 跳过已完成的题目
    if completed_ids:
        problems_to_evaluate = [p for p in problems if p["id"] not in completed_ids]
        skipped_count = len(problems) - len(problems_to_evaluate)
        print(f"⏭️  跳过 {skipped_count} 个已完成题目")
        problems = problems_to_evaluate

    if not problems:
        print("\n✅ 所有题目已完成！跳过评估，直接生成最终报告...")
        # 即使所有题目已完成，也要计算汇总并保存最终结果
        summary = calculate_summary(results)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        timestamped_output = output_file.replace(".json", f"_{timestamp}.json")

        final_output = {
            "metadata": {
                "evaluation_time": datetime.now().isoformat(),
                "timestamp": timestamp,
                "num_problems": len(results),
                "num_samples_per_problem": num_samples,
                "total_api_calls": len(results) * num_samples,
                "model": model_name,
                "model_display_name": model_display_name,
                "model_type": model_config["model_type"],
                "model_platform": str(model_config["platform"]),
                "judge_model": "gpt-4o",
                "evaluation_type": "pass@k",
                "no_solution_problem_ids": list(NO_SOLUTION_PROBLEM_IDS),
                "problem_ids_evaluated": [r["id"] for r in results],
            },
            "summary": summary,
            "results": results,
        }

        with open(timestamped_output, "w", encoding="utf-8") as f:
            json.dump(final_output, f, ensure_ascii=False, indent=2)

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(final_output, f, ensure_ascii=False, indent=2)

        print("\n📊 最终结果已保存至:")
        print(f"  - {output_file}")
        print(f"  - {timestamped_output}")
        return final_output

    print("=" * 60)
    print("AIME Pass@k 评估")
    print("=" * 60)
    print(f"模型: {model_display_name}")
    print("Judge: GPT-4o (Azure)")
    print(f"总题目数量: {total_problems}")
    print(f"已完成: {len(completed_ids)}")
    print(f"还需评估: {len(problems)}")
    print(f"每题采样次数: {num_samples}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    for i, problem in enumerate(problems):
        print(
            f"\n进度: {i+1}/{len(problems)} (总进度: {len(results)+1}/{total_problems})"
        )
        result = evaluate_single_problem(
            problem, model, judge_model, num_samples, delay
        )
        results.append(result)

        # 每完成一个问题就保存一次（防止中途失败丢失数据）
        save_intermediate_results(results, output_file)

    # 计算总体统计
    summary = calculate_summary(results)

    # 生成带时间戳的输出文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamped_output = output_file.replace(".json", f"_{timestamp}.json")

    # 保存最终结果
    final_output = {
        "metadata": {
            "evaluation_time": datetime.now().isoformat(),
            "timestamp": timestamp,
            "num_problems": len(problems),
            "num_samples_per_problem": num_samples,
            "total_api_calls": len(problems) * num_samples,
            "model": model_name,
            "model_display_name": model_display_name,
            "model_type": model_config["model_type"],
            "model_platform": str(model_config["platform"]),
            "judge_model": "gpt-4o",
            "evaluation_type": "pass@k",
            "no_solution_problem_ids": list(NO_SOLUTION_PROBLEM_IDS),
            "problem_ids_evaluated": [p["id"] for p in problems],
        },
        "summary": summary,
        "results": results,
    }

    # 保存到带时间戳的文件
    with open(timestamped_output, "w", encoding="utf-8") as f:
        json.dump(final_output, f, ensure_ascii=False, indent=2)

    # 同时保存到默认文件名（覆盖）
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("评估完成！")
    print("=" * 60)
    print("结果已保存到:")
    print(f"  - {output_file} (最新结果)")
    print(f"  - {timestamped_output} (带时间戳)")
    print("\n总体统计:")

    # 处理可能为 None 的情况
    if summary["pass@1"] is not None:
        print(
            f"  Pass@1:  {summary['pass@1']:.2%} ({summary['pass@1_count']}/{summary['pass@1_valid']})"
        )
    else:
        print("  Pass@1:  N/A (采样数不足)")

    if summary["pass@3"] is not None:
        print(
            f"  Pass@3:  {summary['pass@3']:.2%} ({summary['pass@3_count']}/{summary['pass@3_valid']})"
        )
    else:
        print("  Pass@3:  N/A (需要每题至少3次采样)")

    if summary["pass@10"] is not None:
        print(
            f"  Pass@10: {summary['pass@10']:.2%} ({summary['pass@10_count']}/{summary['pass@10_valid']})"
        )
    else:
        print("  Pass@10: N/A (需要每题至少10次采样)")

    return final_output


def load_existing_results(output_file: str) -> tuple[list, set]:
    """加载已有的结果文件，返回 (已完成的结果列表, 已完成的题目ID集合)"""
    if not os.path.exists(output_file):
        return [], set()

    try:
        with open(output_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 兼容两种格式：{'results': [...]} 或 直接 [...]
        if isinstance(data, dict):
            results = data.get("results", [])
        elif isinstance(data, list):
            results = data
        else:
            return [], set()

        completed_ids = {r["id"] for r in results if "id" in r}
        print(f"📂 从 {output_file} 加载了 {len(results)} 个已完成的结果")
        print(f"   已完成的题目ID: {sorted(completed_ids)}")

        return results, completed_ids

    except Exception as e:
        print(f"⚠️ 加载结果文件失败: {e}，将从头开始")
        return [], set()


def save_intermediate_results(results: list, output_file: str):
    """保存中间结果"""
    intermediate = {"status": "in_progress", "results": results}
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(intermediate, f, ensure_ascii=False, indent=2)


def calculate_summary(results: list) -> dict:
    """计算总体统计，只统计有效的 pass@k 值（非 None）"""
    # 过滤掉 None 值，只统计有效结果
    valid_pass1 = [r for r in results if r.get("pass@1") is not None]
    valid_pass3 = [r for r in results if r.get("pass@3") is not None]
    valid_pass10 = [r for r in results if r.get("pass@10") is not None]

    pass1_count = sum(1 for r in valid_pass1 if r.get("pass@1"))
    pass3_count = sum(1 for r in valid_pass3 if r.get("pass@3"))
    pass10_count = sum(1 for r in valid_pass10 if r.get("pass@10"))

    total = len(results)

    return {
        "pass@1": pass1_count / len(valid_pass1) if valid_pass1 else None,
        "pass@3": pass3_count / len(valid_pass3) if valid_pass3 else None,
        "pass@10": pass10_count / len(valid_pass10) if valid_pass10 else None,
        "pass@1_count": pass1_count,
        "pass@3_count": pass3_count,
        "pass@10_count": pass10_count,
        "pass@1_valid": len(valid_pass1),
        "pass@3_valid": len(valid_pass3),
        "pass@10_valid": len(valid_pass10),
        "total_problems": total,
    }


if __name__ == "__main__":
    import argparse

    # 显示支持的模型列表
    model_choices = list(MODEL_CONFIGS.keys())
    model_help = "选择模型: " + ", ".join(
        [f"{k} ({v['display_name']})" for k, v in MODEL_CONFIGS.items()]
    )

    parser = argparse.ArgumentParser(description="AIME Pass@k 评估 - 支持多模型")
    parser.add_argument(
        "--model", type=str, default="gpt-4o", choices=model_choices, help=model_help
    )
    parser.add_argument("--samples", type=int, default=10, help="每题采样次数")
    parser.add_argument("--delay", type=float, default=2.0, help="API调用间隔(秒)")
    parser.add_argument("--ids", type=int, nargs="+", help="指定评估的题目ID")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出文件 (默认: {model}_pass_at_k_results.json)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="断点续传：从已有结果文件继续评估（跳过已完成题目）",
    )
    parser.add_argument("--list-models", action="store_true", help="列出所有支持的模型")

    args = parser.parse_args()

    # 如果只是列出模型
    if args.list_models:
        print("\n支持的模型:")
        print("=" * 60)
        for name, config in MODEL_CONFIGS.items():
            print(f"  {name:<20} - {config['display_name']}")
            print(f"                       Model Type: {config['model_type']}")
        print("=" * 60)
        print("\n用法示例:")
        print("  python evaluate_pass_at_k.py --model gpt-4o --samples 3")
        print("  python evaluate_pass_at_k.py --model qwen2.5-32b --samples 10")
        print(
            "  python evaluate_pass_at_k.py --model qwen3-32b --samples 10 --ids 1 2 3"
        )
        print("  python evaluate_pass_at_k.py --model qwq-32b --samples 10")
        print(
            "  python evaluate_pass_at_k.py --model qwen2.5-32b --samples 10 --resume  # 断点续传"
        )
    else:
        run_evaluation(
            model_name=args.model,
            num_samples=args.samples,
            delay=args.delay,
            problem_ids=args.ids,
            output_file=args.output,
            resume=args.resume,
        )
