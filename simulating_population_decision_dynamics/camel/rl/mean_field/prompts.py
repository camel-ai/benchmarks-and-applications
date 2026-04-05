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
from typing import Any

import torch
from camel.agents import ChatAgent
from camel.rl.mean_field.utils import model_generate


def _extract_response_content(response: Any) -> str:
    """Extract text content from model response objects across backends."""
    if hasattr(response, "msg") and getattr(response.msg, "content", None):
        return response.msg.content

    choices = getattr(response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", "") if message else ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
                else:
                    text_parts.append(str(item))
            return "\n".join(part for part in text_parts if part).strip()

    raise TypeError(
        "Unsupported response type for mean-field generation: "
        f"{type(response).__name__}"
    )


def build_state(item):
    """Build a semantic state string by categorizing user information and predicting possible text content."""
    # Basic user attributes
    user_location = item.get("user_location", "未知地区")
    user_description = item.get("user_description", "未知")
    friends_count = item.get("friends_count", 0)
    followers_count = item.get("followers_count", 0)
    verified = item.get("verified", False)
    verified_type = item.get("verified_type", -1)
    gender = "男性" if item.get("gender") == "m" else "女性"

    # Interaction data
    reposts_count = item.get("reposts_count", 0)
    comments_count = item.get("comments_count", 0)
    attitudes_count = item.get("attitudes_count", 0)

    # Categorize friends_count
    if friends_count < 10:
        friends_level = "非常少"
    elif 10 <= friends_count <= 30:
        friends_level = "较少"
    elif 31 <= friends_count <= 1000:
        friends_level = "适中"
    elif 1001 <= friends_count <= 3000:
        friends_level = "较多"
    else:
        friends_level = "非常多"

    # Categorize followers_count as influence level
    if followers_count < 100:
        influence_level = "非常小"
    elif 101 <= followers_count <= 500:
        influence_level = "较小"
    elif 501 <= followers_count <= 1000:
        influence_level = "适中"
    elif 1001 <= followers_count <= 10000:
        influence_level = "较大"
    else:
        influence_level = "非常大"

    # Determine activity level
    total_interactions = reposts_count + comments_count + attitudes_count
    if total_interactions < 10:
        activity_level = "不活跃"
    elif 10 <= total_interactions <= 100:
        activity_level = "较活跃"
    else:
        activity_level = "非常活跃"

    # Verified status description
    if verified:
        verified_status = f"认证用户（类型 {verified_type}）"
    else:
        verified_status = "非认证用户"

    # Build state description
    state = (
        f"来自{user_location}，描述为{user_description}的{gender}网友，"
        f"朋友数量{friends_level}，影响力{influence_level}，"
        f"动态互动情况为{activity_level}，{verified_status}。"
    )
    return state


def build_prompt(
    state,
    topic,
    hot_comment,
    mean_field,
    related_cases_info,
    alg="none",
    model_type=None,
):
    """
    构建优化后的 prompt，包括用户信息、主题、关键词以及相关案例。
    Args:
        state: 当前用户的状态信息。
        topic: 当前讨论的主题。
        mean_field: 当前的 mean field。
        related_cases_info: 最相关案例的信息。
    Returns:
        包含用户信息、主题、关键词和案例的 prompt。
    """

    prompt = f"当前讨论的话题是：{topic}"

    if hot_comment != "暂无最新热门评论":
        prompt += f"{hot_comment}"
    if mean_field != "":
        prompt += f"重点参考已有的网友们评论情况：{mean_field}。\n"
    if related_cases_info != "":
        prompt += f"以下最相关的案例是：\n{related_cases_info}。\n"
    # 用户信息
    prompt += f"网友资料：{state}\n"

    if "gpt" in model_type or "DeepSeek" in model_type:
        prompt += (
            "根据其他网友的评论情况，请推测该网友可能的情绪、观点和立场，"
            "模拟该网友进行转发微博或评论，要求直接输出模拟的内容。"
        )
    else:
        if alg == "state_sft":
            prompt += "根据上述信息，模仿该网友进行转发微博或评论："
        else:
            prompt += (
                "根据其他网友的评论情况，请推测该网友可能的情绪、观点和立场，"
                "模拟该网友进行转发微博或评论："
            )
            # "根据上述信息，模仿该网友进行转发微博或评论：")

    return prompt


async def calculate_mean_field(
    topic,
    states,
    actions,
    pre_mean_field,
    model: ChatAgent,
    **kwargs,
):
    """
    使用 LLM 或 GPT 计算指定索引的 mean field。
    """

    state_action_prompt = ""

    end_prompt = (
        "请你结合以上信息，总结网友的评论分布情况，方便后续网友快速了解已有讨论内容，对以下 6 个方面，根据重要性的顺序进行回答："
        "1. 立场分布：大部分网友们是持有反对意见，还是支持？"
        "2. 观点分布：网友们有哪些观点？请总结主要的观点内容"
        "3. 情绪分布：大部分网友是生气、兴奋、质疑、焦虑?是积极倾向、消极，还是中立？"
        "4. 行为分布：他们更倾向于转发，还是评论？"
        "5. 话题真实性：网友们如何评价该话题的真实性？网友们是相信，还是质疑？"
        "6. 发言意图：网友的评论主要是提问、发表个人观点，还是转播信息？"
        "任务：请使用 200 字左右的中文总结回答，并确保信息结构清晰、简洁明了。"
    )

    for i, (s_prev, a_prev) in enumerate(zip(states, actions)):
        state_action_prompt += f"第{i + 1}个网友评论：{a_prev}\n"
    prompt = (
        f"当前话题：{topic}\n"
        f"过往网友评论总结：{pre_mean_field}。\n"
        f"最新网友讨论情况：\n{state_action_prompt}\n"
    ) + end_prompt

    model_type = model.model_type.value
    if "gpt" in model_type or "DeepSeek" in model_type:
        from camel.messages import BaseMessage

        msg = BaseMessage.make_user_message(role_name="user", content=prompt)
        response = await model.model_backend.arun(
            messages=[
                model.system_message.to_openai_system_message(),
                msg.to_openai_user_message(),
            ]
        )
        generated_mean_field = _extract_response_content(response).strip()
        return generated_mean_field, torch.tensor(0.0)
    else:
        # Fallback for local models
        generated_texts = model_generate(prompt, model, model.tokenizer, model.device)
        return generated_texts, torch.tensor([0.0], device=model.device)
