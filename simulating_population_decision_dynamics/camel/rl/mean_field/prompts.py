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
    user_location = item.get("user_location", "Unknown location")
    user_description = item.get("user_description", "Unknown")
    friends_count = item.get("friends_count", 0)
    followers_count = item.get("followers_count", 0)
    verified = item.get("verified", False)
    verified_type = item.get("verified_type", -1)
    gender = "Male" if item.get("gender") == "m" else "Female"

    # Interaction data
    reposts_count = item.get("reposts_count", 0)
    comments_count = item.get("comments_count", 0)
    attitudes_count = item.get("attitudes_count", 0)

    # Categorize friends_count
    if friends_count < 10:
        friends_level = "very few"
    elif 10 <= friends_count <= 30:
        friends_level = "few"
    elif 31 <= friends_count <= 1000:
        friends_level = "moderate"
    elif 1001 <= friends_count <= 3000:
        friends_level = "many"
    else:
        friends_level = "very many"

    # Categorize followers_count as influence level
    if followers_count < 100:
        influence_level = "very low"
    elif 101 <= followers_count <= 500:
        influence_level = "low"
    elif 501 <= followers_count <= 1000:
        influence_level = "moderate"
    elif 1001 <= followers_count <= 10000:
        influence_level = "high"
    else:
        influence_level = "very high"

    # Determine activity level
    total_interactions = reposts_count + comments_count + attitudes_count
    if total_interactions < 10:
        activity_level = "inactive"
    elif 10 <= total_interactions <= 100:
        activity_level = "moderately active"
    else:
        activity_level = "very active"

    # Verified status description
    if verified:
        verified_status = f"verified user (type {verified_type})"
    else:
        verified_status = "non-verified user"

    # Build state description
    state = (
        f"A {gender} user from {user_location}, described as {user_description}, "
        f"with {friends_level} friends, influence level {influence_level}, "
        f"activity level {activity_level}, {verified_status}."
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
    Build an optimized prompt including user info, topic, keywords, and related cases.
    Args:
        state: The current user's state information.
        topic: The current discussion topic.
        mean_field: The current mean field.
        related_cases_info: Information on the most relevant cases.
    Returns:
        A prompt containing user info, topic, keywords, and cases.
    """

    prompt = f"The current discussion topic is: {topic}"

    if hot_comment != "No hot comments yet":
        prompt += f"{hot_comment}"
    if mean_field != "":
        prompt += (
            f"Pay close attention to existing user comment trends: {mean_field}.\n"
        )
    if related_cases_info != "":
        prompt += f"The most relevant cases are:\n{related_cases_info}.\n"
    # User info
    prompt += f"User profile: {state}\n"

    if "gpt" in model_type or "DeepSeek" in model_type:
        prompt += (
            "Based on other users' comments, please infer this user's likely emotions, "
            "views, and stance, then simulate this user posting a repost or comment. "
            "Output the simulated content directly."
        )
    else:
        if alg == "state_sft":
            prompt += "Based on the above information, imitate this user and write a repost or comment:"
        else:
            prompt += (
                "Based on other users' comments, please infer this user's likely emotions, "
                "views, and stance, then simulate this user posting a repost or comment:"
            )
            # "Based on the above information, imitate this user and write a repost or comment:")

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
    Use an LLM or GPT to compute the mean field at the specified index.
    """

    state_action_prompt = ""

    end_prompt = (
        "Based on the above information, please summarize the distribution of user comments "
        "to help subsequent users quickly understand the existing discussion. "
        "Answer the following 6 aspects in order of importance:\n"
        "1. Stance distribution: Do most users hold opposing or supporting views?\n"
        "2. Opinion distribution: What opinions do users have? Summarize the main viewpoints.\n"
        "3. Sentiment distribution: Are most users angry, excited, skeptical, or anxious? "
        "Is the overall tone positive, negative, or neutral?\n"
        "4. Behavior distribution: Do users tend to repost or comment?\n"
        "5. Topic credibility: How do users assess the authenticity of the topic? "
        "Do they believe it or doubt it?\n"
        "6. Intent: Are users primarily asking questions, expressing personal opinions, "
        "or spreading information?\n"
        "Task: Please respond with a summary of about 200 words, "
        "ensuring the information is clearly structured and concise."
    )

    for i, (s_prev, a_prev) in enumerate(zip(states, actions)):
        state_action_prompt += f"User {i + 1} comment: {a_prev}\n"
    prompt = (
        f"Current topic: {topic}\n"
        f"Summary of previous user comments: {pre_mean_field}.\n"
        f"Latest user discussion:\n{state_action_prompt}\n"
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
