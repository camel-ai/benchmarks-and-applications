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
Utility functions for batch evaluating Weibo comments with a mean-field style
prompt. Designed to work with CAMEL ChatAgent backends, including VLLM.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional

from camel.agents import ChatAgent

__all__ = [
    "build_eval_prompt",
    "extract_json",
    "call_agent_for_evaluation_async",
    "call_agent_for_evaluation",
]


def build_eval_prompt(topic: str, comments: List[str]) -> str:
    """Build the evaluation prompt for a batch of comments."""
    prompt_header = f"""请你扮演资深舆论内容分析专家。现在有多条网友的评论，请对评论进行客观地分析，以评估网友评论中对下述话题的情感、立场及其观点意向。

讨论话题是：{topic}
任务要求：
请对每条评论从以下 9 个维度进行分析，并严格按照 JSON 格式返回结果。特例："@_@" 属于颜文字，常表示“惊讶、困惑”或“呆住了”.

1. rumor（谣言传播）从 ["spread", "counter"] 选择。
   - "counter": 该评论意在辟谣，不相信当前讨论的话题，包括具有依据的阐述事实、怀疑讨论内容的真实性、期待真相和直接指出其虚假性等，具有辟谣的作用。
   - "spread": 不属于 "counter" 的所有评论。包括因为相信话题是真的而表达的言论、转发微博、@用户名、重复话题内容、对话题内容表达情绪都属于传播行为。

2. sentiment_state（情绪状态）
   - 从 ["angry", "calm", "happy", "sad", "fear", "surprise"] 选择。转发微博属于 calm。

3. sentiment_tendency（情绪倾向）
   - 从 ["positive", "negative", "neutral"] 选择。请特别注意是否有隐含的消极情绪。

4. behavior_type（行为类型）
   - 从 ["comment", "share"] 选择。

5. stance（立场）
   - 从 ["support", "oppose", "neutral"] 选择。

6. belief_degree（真实性判断）
   - 从 ["believe", "doubt"] 选择。

7. keywords（关键词提取）
   - 以数组形式返回关键词，例如 ["政策", "经济"]。如果评论无意义，则返回 [""]。

8. subjectivity（主客观）
   - 从 ["subjective", "objective"] 选择。

9. intent_classification（评论意图）
   - 从 ["question", "promotion", "opinion"] 选择。
"""

    comments_part = f"{len(comments)}个网友评论如下：\n"
    for idx, c in enumerate(comments, start=1):
        comments_part += f'第{idx}个网友的评论是："{c}"\n'

    prompt_middle = (
        "\n输出格式：\n"
        f"请严格按照以下 JSON 数组格式返回对{len(comments)}个评论的评估，不要输出除 JSON 以外的任何内容："
    )
    prompt_footer = """
```json
[
  {
    "rumor": "spread",
    "sentiment_state": "calm",
    "sentiment_tendency": "neutral",
    "behavior_type": "share",
    "stance": "neutral",
    "belief_degree": "believe",
    "keywords": ["转发", "微博"],
    "subjectivity": "objective",
    "intent_classification": "promotion"
  },
  {
    "rumor": "counter",
    "sentiment_state": "angry",
    "sentiment_tendency": "negative",
    "behavior_type": "comment",
    "stance": "oppose",
    "belief_degree": "doubt",
    "keywords": ["假", "不可能"],
    "subjectivity": "subjective",
    "intent_classification": "opinion"
  }
]
```"""

    return prompt_header + comments_part + prompt_middle + prompt_footer


def extract_json(output: str) -> Optional[Any]:
    """Best-effort JSON extraction from model output."""
    try:
        return json.loads(output)
    except Exception:
        pass

    match_json_block = re.search(r"```json\s*([\s\S]*?)\s*```", output, re.IGNORECASE)
    if match_json_block:
        json_str = match_json_block.group(1).strip()
        try:
            return json.loads(json_str)
        except Exception:
            pass

    match_code_block = re.search(r"```([\s\S]*?)```", output)
    if match_code_block:
        json_str = match_code_block.group(1).strip()
        try:
            return json.loads(json_str)
        except Exception:
            pass

    start = output.find("{")
    end = output.rfind("}")
    if start != -1 and end != -1 and start < end:
        try:
            return json.loads(output[start : end + 1].strip())
        except Exception:
            pass
    return None


async def call_agent_for_evaluation_async(
    agent: ChatAgent,
    topic: str,
    comments: List[str],
    *,
    batch_size: int = 5,
    temperature: float = 0.0,
) -> List[Dict[str, Any]]:
    """Call a ChatAgent (e.g., VLLM-backed) to evaluate comments in batches."""
    all_results: List[Dict[str, Any]] = []

    async def evaluate_batch(batch_comments: List[str]) -> List[Dict[str, Any]]:
        prompt = build_eval_prompt(topic, batch_comments)

        # Use astep to keep compatibility with VLLM/OpenAI backends.
        attempt = 0
        parsed: Any = []
        while len(parsed) != len(batch_comments):
            try:
                resp = await agent.astep(prompt)
                output_text = resp.msg.content
                parsed = extract_json(output_text) or []
                attempt += 1
                if attempt >= 2:
                    if isinstance(parsed, list) and len(parsed) == len(batch_comments):
                        break
                    # Pad with empty dicts to avoid infinite loops and keep
                    # downstream metrics aligned.
                    missing = len(batch_comments) - len(parsed)
                    parsed = parsed if isinstance(parsed, list) else []
                    parsed.extend([{}] * missing)
                    break
            except Exception as e:
                message = str(e).lower()
                # If the prompt is too long for the model context window, split
                # the batch and retry with smaller prompts instead of returning
                # an empty/partial response.
                if len(batch_comments) > 1 and (
                    "maximum context length" in message
                    or "requested 0 output tokens" in message
                    or "context length" in message
                    or "input prompt" in message
                ):
                    mid = max(1, len(batch_comments) // 2)
                    left = await evaluate_batch(batch_comments[:mid])
                    right = await evaluate_batch(batch_comments[mid:])
                    return left + right
                print(f"Error during agent evaluation: {e}")
                parsed = [{} for _ in batch_comments]
                break
        if not isinstance(parsed, list):
            parsed = [{} for _ in batch_comments]
        if len(parsed) != len(batch_comments):
            parsed = list(parsed[: len(batch_comments)])
            if len(parsed) < len(batch_comments):
                parsed.extend([{}] * (len(batch_comments) - len(parsed)))
        return parsed

    for start_idx in range(0, len(comments), batch_size):
        batch_comments = comments[start_idx : start_idx + batch_size]
        parsed = await evaluate_batch(batch_comments)
        all_results.extend(parsed)
    return all_results


def call_agent_for_evaluation(
    agent: ChatAgent,
    topic: str,
    comments: Iterable[str],
    *,
    batch_size: int = 5,
    temperature: float = 0.0,
) -> List[Dict[str, Any]]:
    """Synchronous wrapper around the async evaluator."""
    import asyncio

    return asyncio.run(
        call_agent_for_evaluation_async(
            agent=agent,
            topic=topic,
            comments=list(comments),
            batch_size=batch_size,
            temperature=temperature,
        )
    )
