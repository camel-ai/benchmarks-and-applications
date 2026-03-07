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
AIME Math Problem Pass@k Evaluation Script
Generate multiple solutions for each problem using CAMEL ChatAgent, calculate Pass@3 and Pass@10
Support multiple models: GPT-4o (Azure), DeepSeek-R1-Distill-Qwen-32B, QwQ-32B (ModelScope)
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

# Load environment variables
load_dotenv(dotenv_path=".env")

# ==================== Model Configuration ====================
# Azure GPT-4o Configuration
AZURE_API_KEY = os.getenv(
    "AZURE_API_KEY",
    "9uKNtiZhmZ4sv7zLnSlotomFZKm7duybxVE1chhsPS9TQC3pVmoAJQQJ99BKACYeBjFXJ3w3AAABACOG1TNH",
)
AZURE_API_URL = "https://eigentairesource.openai.azure.com/"
AZURE_API_VERSION = "2024-12-01-preview"

# ModelScope API Configuration
MODELSCOPE_API_KEY = os.getenv(
    "MODELSCOPE_SDK_TOKEN", "ms-df6198ff-8eb1-4487-a4a7-df5a576f2aab"
)
MODELSCOPE_API_URL = "https://api-inference.modelscope.cn/v1/"

# Supported model configurations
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
            "extra_body": {"enable_thinking": False},  # Qwen3 requires this parameter
        },
    },
    "qwq-32b": {
        "platform": ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        "model_type": "Qwen/QwQ-32B-Preview",
        "api_key": MODELSCOPE_API_KEY,
        "url": MODELSCOPE_API_URL,
        "display_name": "QwQ-32B-Preview (ModelScope)",
        "model_config_dict": {
            "max_tokens": 8192,  # QwQ is a reasoning model, may need longer output
            "temperature": 0.7,
        },
    },
}


def create_model(model_name: str):
    """Create corresponding model instance based on model name"""
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unsupported model: {model_name}, options: {list(MODEL_CONFIGS.keys())}"
        )

    config = MODEL_CONFIGS[model_name]

    # Build parameters
    kwargs = {
        "model_platform": config["platform"],
        "model_type": config["model_type"],
        "api_key": config["api_key"],
        "url": config["url"],
        "model_config_dict": config["model_config_dict"],
    }

    # Azure requires additional api_version
    if "api_version" in config:
        kwargs["api_version"] = config["api_version"]

    return ModelFactory.create(**kwargs)


def create_judge_model():
    """Create model for Judge (always use GPT-4o)"""
    config = MODEL_CONFIGS["gpt-4o"]
    return ModelFactory.create(
        model_platform=config["platform"],
        model_type=config["model_type"],
        api_key=config["api_key"],
        url=config["url"],
        api_version=config["api_version"],
        model_config_dict={
            "max_tokens": 2048,
            "temperature": 0.0,  # Judge uses deterministic output
        },
    )


# System prompt - enhanced handling for unsolvable problems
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
    """Extract answer from solution process in \\boxed{} format"""
    # Match \boxed{...} format, support more content types
    patterns = [
        r"\\boxed\{([^{}]+)\}",  # Generic matching
        r"boxed\{([^{}]+)\}",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, solution_text)
        if matches:
            # Get the last matched answer
            answer = matches[-1].strip()
            return answer

    return None


def normalize_answer(answer: str) -> str:
    """Normalize answer format for comparison"""
    if answer is None:
        return ""

    answer = str(answer).strip().upper()

    # Handle unsolvable markers
    no_solution_variants = [
        "NO_SOLUTION",
        "NO SOLUTION",
        "NOSOLUTION",
        "no solution",
        "unsolvable",
        "IMPOSSIBLE",
        "UNDEFINED",
    ]
    for variant in no_solution_variants:
        if variant in answer:
            return "NO_SOLUTION"

    # Remove extra spaces
    answer = re.sub(r"\s+", "", answer)

    return answer


def compare_answers(generated: str, correct: str) -> bool:
    """Compare whether generated answer matches correct answer"""
    gen_norm = normalize_answer(generated)
    correct_norm = normalize_answer(correct)

    if gen_norm == correct_norm:
        return True

    # Try numeric comparison (support fraction format)
    try:
        # Handle fraction format (e.g., 24/5)
        def eval_number(s: str) -> float:
            s = (
                s.replace("*", "")
                .replace("π", str(3.141592653589793))
                .replace("PI", str(3.141592653589793))
            )
            # If contains division, evaluate directly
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

    # For math expressions, perform simple string matching
    gen_simplified = re.sub(r"[^a-zA-Z0-9+\-*/()]", "", gen_norm.lower())
    correct_simplified = re.sub(r"[^a-zA-Z0-9+\-*/()]", "", correct_norm.lower())

    return gen_simplified == correct_simplified


# List of unsolvable problem IDs
NO_SOLUTION_PROBLEM_IDS = {8, 10, 12, 13, 27}

# Judge system prompt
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
    """Use ChatAgent to solve a math problem once, return (solution_text, extracted_answer)"""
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
            print(f"    Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"    Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                return "", None

    return "", None


def judge_no_solution(
    problem_text: str, solution_text: str, judge_model, max_retries: int = 3
) -> dict:
    """Use LLM to judge whether solution for unsolvable problem is correct (always use GPT-4o as Judge)"""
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

            # Try to parse JSON response
            result = parse_judge_response(judge_response)
            result["raw_response"] = judge_response
            return result

        except Exception as e:
            print(f"    Judge attempt {attempt + 1}/{max_retries} failed: {e}")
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
    """Parse Judge's JSON response"""
    # Method 1: Try to find complete JSON object (from first { to last })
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

    # Method 2: Try to extract each field with regex
    is_correct = False
    process_quality = "unknown"
    reasoning = ""

    # Extract is_correct
    is_correct_match = re.search(
        r'"is_correct"\s*:\s*(true|false)', response, re.IGNORECASE
    )
    if is_correct_match:
        is_correct = is_correct_match.group(1).lower() == "true"

    # Extract process_quality
    quality_match = re.search(r'"process_quality"\s*:\s*"([^"]*)"', response)
    if quality_match:
        process_quality = quality_match.group(1)

    # Extract reasoning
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
    """Evaluate multiple samples for a single problem"""
    problem_id = problem["id"]
    problem_text = problem["problem"]
    correct_answer = problem["correct_answer"]
    is_no_solution_problem = problem_id in NO_SOLUTION_PROBLEM_IDS

    print(f"\n[ID {problem_id}] Evaluating...")
    print(f"  Problem: {problem_text[:80]}...")
    print(f"  Correct answer: {correct_answer}")
    if is_no_solution_problem:
        print("  This is an unsolvable problem, will use Judge for review")

    samples = []
    correct_count = 0

    for i in range(num_samples):
        print(f"  Sample {i+1}/{num_samples}...", end=" ")

        solution, answer = solve_problem_once(problem_text, model)

        # Check if generation failed (empty solution)
        if not solution or len(solution.strip()) == 0:
            print("Failed (empty content)")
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
            # Wait a bit after failure before continuing
            if i < num_samples - 1:
                time.sleep(delay * 2)
            continue

        # Decide evaluation method based on problem type
        if is_no_solution_problem:
            # Unsolvable problem: use Judge for review
            print(f"Answer: {answer}, calling Judge for review...", end=" ")
            judge_result = judge_no_solution(problem_text, solution, judge_model)
            is_correct = judge_result.get("is_correct", False)

            if is_correct:
                correct_count += 1
                print(
                    f"Judge confirmed correct ({judge_result.get('process_quality', 'N/A')})"
                )
            else:
                print(
                    f"Judge confirmed incorrect: {judge_result.get('reasoning', '')[:50]}..."
                )

            samples.append(
                {
                    "sample_index": i + 1,
                    "extracted_answer": answer,
                    "is_correct": is_correct,
                    "solution_length": len(solution),
                    "solution_text": solution,  # Save complete solution for review
                    "judge_result": judge_result,
                    "generation_failed": False,
                }
            )
        else:
            # Problem with definite answer: compare answers directly
            is_correct = compare_answers(answer or "", correct_answer)

            if is_correct:
                correct_count += 1
                print(f"✓ {answer}")
            else:
                print(f"✗ {answer} (expected: {correct_answer})")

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

    # Calculate pass@k
    # Only calculate pass@k when sample count >= k, otherwise mark as None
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

    # Print results
    pass3_str = str(pass_at_3) if pass_at_3 is not None else "N/A (need >=3 samples)"
    pass10_str = (
        str(pass_at_10) if pass_at_10 is not None else "N/A (need >=10 samples)"
    )
    print(
        f"  Result: {correct_count}/{num_samples} correct, pass@3={pass3_str}, pass@10={pass10_str}"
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
    """Run complete Pass@k evaluation

    Args:
        model_name: Model name
        ground_truth_file: Problem file path
        output_file: Output file path
        num_samples: Number of samples per problem
        delay: API call interval (seconds)
        problem_ids: List of specific problem IDs to evaluate
        resume: Whether to resume from existing results file (default: False)
    """

    # Get model configuration
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unsupported model: {model_name}, options: {list(MODEL_CONFIGS.keys())}"
        )

    model_config = MODEL_CONFIGS[model_name]
    model_display_name = model_config["display_name"]

    # Create model instance
    print(f"Initializing model: {model_display_name}...")
    model = create_model(model_name)

    # Create Judge model (always use GPT-4o)
    print("Initializing Judge model: GPT-4o (Azure)...")
    judge_model = create_judge_model()

    # Default output filename based on model name
    if output_file is None:
        output_file = f"{model_name}_pass_at_k_results.json"

    # Load ground truth
    with open(ground_truth_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    problems = data.get("ground_truth", [])

    # If specific problem IDs specified, only evaluate those problems
    if problem_ids:
        problems = [p for p in problems if p["id"] in problem_ids]

    # Resume mode: load completed results
    completed_ids = set()
    total_problems = len(problems)
    if resume:
        results, completed_ids = load_existing_results(output_file)
        print(f"\nResume mode: loaded {len(results)} completed problems")
        if completed_ids:
            print(f"   Completed problem IDs: {sorted(completed_ids)}")
    else:
        results = []
        print("\nNew start mode")

    # Skip completed problems
    if completed_ids:
        problems_to_evaluate = [p for p in problems if p["id"] not in completed_ids]
        skipped_count = len(problems) - len(problems_to_evaluate)
        print(f"Skipping {skipped_count} completed problems")
        problems = problems_to_evaluate

    if not problems:
        print(
            "\nAll problems completed! Skipping evaluation, generating final report..."
        )
        # Even if all problems completed, calculate summary and save final results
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

        print("\n📊 Final results saved to:")
        print(f"  - {output_file}")
        print(f"  - {timestamped_output}")
        return final_output

    print("=" * 60)
    print("AIME Pass@k Evaluation")
    print("=" * 60)
    print(f"Model: {model_display_name}")
    print("Judge: GPT-4o (Azure)")
    print(f"Total problems: {total_problems}")
    print(f"Completed: {len(completed_ids)}")
    print(f"Still need to evaluate: {len(problems)}")
    print(f"Samples per problem: {num_samples}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    for i, problem in enumerate(problems):
        print(
            f"\nProgress: {i+1}/{len(problems)} (total progress: {len(results)+1}/{total_problems})"
        )
        result = evaluate_single_problem(
            problem, model, judge_model, num_samples, delay
        )
        results.append(result)

        # Save after each problem completes (prevent data loss if interrupted)
        save_intermediate_results(results, output_file)

    # Calculate overall statistics
    summary = calculate_summary(results)

    # Generate output filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamped_output = output_file.replace(".json", f"_{timestamp}.json")

    # Save final results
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

    # Save to timestamped file
    with open(timestamped_output, "w", encoding="utf-8") as f:
        json.dump(final_output, f, ensure_ascii=False, indent=2)

    # Also save to default filename (overwrite)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_output, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)
    print("Results saved to:")
    print(f"  - {output_file} (latest results)")
    print(f"  - {timestamped_output} (with timestamp)")
    print("\nOverall statistics:")

    # Handle possible None values
    if summary["pass@1"] is not None:
        print(
            f"  Pass@1:  {summary['pass@1']:.2%} ({summary['pass@1_count']}/{summary['pass@1_valid']})"
        )
    else:
        print("  Pass@1:  N/A (insufficient samples)")

    if summary["pass@3"] is not None:
        print(
            f"  Pass@3:  {summary['pass@3']:.2%} ({summary['pass@3_count']}/{summary['pass@3_valid']})"
        )
    else:
        print("  Pass@3:  N/A (need at least 3 samples per problem)")

    if summary["pass@10"] is not None:
        print(
            f"  Pass@10: {summary['pass@10']:.2%} ({summary['pass@10_count']}/{summary['pass@10_valid']})"
        )
    else:
        print("  Pass@10: N/A (need at least 10 samples per problem)")

    return final_output


def load_existing_results(output_file: str) -> tuple[list, set]:
    """Load existing results file, return (completed results list, completed problem IDs set)"""
    if not os.path.exists(output_file):
        return [], set()

    try:
        with open(output_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Compatible with two formats: {'results': [...]} or directly [...]
        if isinstance(data, dict):
            results = data.get("results", [])
        elif isinstance(data, list):
            results = data
        else:
            return [], set()

        completed_ids = {r["id"] for r in results if "id" in r}
        print(f"Loaded {len(results)} completed results from {output_file}")
        print(f"   Completed problem IDs: {sorted(completed_ids)}")

        return results, completed_ids

    except Exception as e:
        print(f"Failed to load results file: {e}, will start from beginning")
        return [], set()


def save_intermediate_results(results: list, output_file: str):
    """Save intermediate results"""
    intermediate = {"status": "in_progress", "results": results}
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(intermediate, f, ensure_ascii=False, indent=2)


def calculate_summary(results: list) -> dict:
    """Calculate overall statistics, only count valid pass@k values (non-None)"""
    # Filter out None values, only count valid results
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

    # Display supported model list
    model_choices = list(MODEL_CONFIGS.keys())
    model_help = "Select model: " + ", ".join(
        [f"{k} ({v['display_name']})" for k, v in MODEL_CONFIGS.items()]
    )

    parser = argparse.ArgumentParser(
        description="AIME Pass@k Evaluation - Support multiple models"
    )
    parser.add_argument(
        "--model", type=str, default="gpt-4o", choices=model_choices, help=model_help
    )
    parser.add_argument(
        "--samples", type=int, default=10, help="Number of samples per problem"
    )
    parser.add_argument(
        "--delay", type=float, default=2.0, help="API call interval (seconds)"
    )
    parser.add_argument(
        "--ids", type=int, nargs="+", help="Specify problem IDs to evaluate"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file (default: {model}_pass_at_k_results.json)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume mode: continue evaluation from existing results file (skip completed problems)",
    )
    parser.add_argument(
        "--list-models", action="store_true", help="List all supported models"
    )

    args = parser.parse_args()

    # If only listing models
    if args.list_models:
        print("\nSupported models:")
        print("=" * 60)
        for name, config in MODEL_CONFIGS.items():
            print(f"  {name:<20} - {config['display_name']}")
            print(f"                       Model Type: {config['model_type']}")
        print("=" * 60)
        print("\nUsage examples:")
        print("  python evaluate_pass_at_k.py --model gpt-4o --samples 3")
        print("  python evaluate_pass_at_k.py --model qwen2.5-32b --samples 10")
        print(
            "  python evaluate_pass_at_k.py --model qwen3-32b --samples 10 --ids 1 2 3"
        )
        print("  python evaluate_pass_at_k.py --model qwq-32b --samples 10")
        print(
            "  python evaluate_pass_at_k.py --model qwen2.5-32b --samples 10 --resume  # Resume mode"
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
