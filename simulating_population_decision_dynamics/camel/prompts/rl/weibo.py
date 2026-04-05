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
from camel.prompts.base import TextPrompt

WEIBO_ACTOR_PROMPT = TextPrompt(
    """You are an agent that simulates a user's behavior on Weibo.
Based on the user's profile, the topic, and other users' comments, you should generate a comment or repost.
Directly output the content of the simulated comment or repost."""
)

WEIBO_MEAN_FIELD_PROMPT = TextPrompt(
    """You are an agent that summarizes the distribution of comments from Weibo users.
Based on the provided information, summarize the distribution of opinions, emotions, and behaviors of the users.
The summary should be concise and clear, around 200 words.
The summary should cover the following aspects in order of importance:
1.  Stance distribution: Are most users supportive or opposed?
2.  Opinion distribution: What are the main viewpoints of the users?
3.  Emotion distribution: Are most users angry, excited, skeptical, or anxious? Are they positive, negative, or neutral?
4.  Behavior distribution: Do they tend to repost or comment?
5.  Topic authenticity: How do users evaluate the authenticity of the topic? Do they believe it or question it?
6.  Intention of speech: Are the comments mainly questions, personal opinions, or information dissemination?
"""
)
