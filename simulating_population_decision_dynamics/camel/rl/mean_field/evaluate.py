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
# NOTE: The original benchmark experiments used Chinese-language prompts to match
# the Weibo dataset. This file uses English per repository policy. The original
# Chinese prompts can be found at: https://github.com/Miracle1207/Mean-Field-LLM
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
    prompt_header = f"""You are an experienced public opinion content analysis expert. \
You are given multiple user comments. Please objectively analyze each comment \
to assess the sentiment, stance, and opinion tendency of users regarding the following topic.

The discussion topic is: {topic}
Task requirements:
Please analyze each comment across the following 9 dimensions and return results strictly in JSON format. \
Special case: "@_@" is an emoticon that typically expresses "surprise, confusion" or "stunned".

1. rumor (rumor propagation) - choose from ["spread", "counter"].
   - "counter": The comment intends to debunk rumors, disbelieve the current topic, including \
fact-based statements, doubts about the topic's authenticity, seeking the truth, or directly \
pointing out its falsity.
   - "spread": All comments not classified as "counter". Includes statements that believe the \
topic is true, reposts, @mentions, repeating topic content, or expressing emotions about \
the topic -- all of which are spreading behavior.

2. sentiment_state (emotional state)
   - choose from ["angry", "calm", "happy", "sad", "fear", "surprise"]. Reposts are classified as calm.

3. sentiment_tendency (emotional tendency)
   - choose from ["positive", "negative", "neutral"]. Pay special attention to any implicit negative emotions.

4. behavior_type (behavior type)
   - choose from ["comment", "share"].

5. stance
   - choose from ["support", "oppose", "neutral"].

6. belief_degree (authenticity judgment)
   - choose from ["believe", "doubt"].

7. keywords (keyword extraction)
   - return keywords as an array, e.g. ["policy", "economy"]. If the comment is meaningless, return [""].

8. subjectivity
   - choose from ["subjective", "objective"].

9. intent_classification (comment intent)
   - choose from ["question", "promotion", "opinion"].
"""

    comments_part = f"The following {len(comments)} user comments are provided:\n"
    for idx, c in enumerate(comments, start=1):
        comments_part += f'Comment {idx}: "{c}"\n'

    prompt_middle = (
        "\nOutput format:\n"
        f"Please return the evaluation of all {len(comments)} comments strictly in the following "
        "JSON array format. Do not output anything other than JSON:"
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
    "keywords": ["repost", "weibo"],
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
    "keywords": ["fake", "impossible"],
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
