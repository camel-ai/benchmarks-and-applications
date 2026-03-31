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
from typing import Any, Dict, List

from camel.environments import Environment


class WeiboMeanFieldEnv(Environment):
    """
    An environment that simulates the mean-field dynamics of Weibo comments.
    """

    def __init__(
        self,
        tweets: List[Dict[str, Any]],
        comment_n: int,
        batch_size: int = 8,
        simulation_start: int = 2,
        alg: str = "mf",
    ):
        self.topic = tweets[0]["text"]
        sorted_tweets = sorted(tweets[1:], key=lambda x: x.get("t", 0))
        self.comment_n = min(len(sorted_tweets), comment_n)
        self.agents_data = [
            {
                "uid": tweet["uid"],
                "text": tweet["text"]
                if tweet["text"]
                else "Repost: " + tweet["original_text"],
                "user_description": tweet.get("user_description", "Unknown"),
                "friends_count": tweet.get("friends_count", 0),
                "followers_count": tweet.get("followers_count", 0),
                "hot_count": tweet.get("reposts_count", 0)
                + tweet.get("attitudes_count", 0)
                + tweet.get("comments_count", 0),
                "fans_count": tweet.get("followers_count", 0)
                + tweet.get("bi_followers_count", 0),
            }
            for tweet in sorted_tweets[: self.comment_n]
        ]
        self.batch_size = batch_size
        self.simulation_start = simulation_start
        self.alg = alg  # Default algorithm

        self.reset()

    def reset(self) -> Dict[str, Any]:
        self.step_counter = 0
        self.results: List[Dict[str, Any]] = []
        self.mean_field = ""
        return self._get_observation()

    def step(self, generated_comments: List[str]) -> (Dict[str, Any], int, bool, Dict):
        # Before simulation_start, always use real comments to align with baseline
        start_idx = self.step_counter * self.batch_size
        end_idx = min(start_idx + self.batch_size, self.comment_n)
        if start_idx < self.simulation_start:
            for i, agent in enumerate(self.agents_data[start_idx:end_idx]):
                if i < len(generated_comments):
                    generated_comments[i] = agent["text"]

        # Optional interventions for ablation baselines
        if self.alg == "mf_w_inter" and self.step_counter == 4:
            interventions = {
                1: "Is this real or fake?",
                3: "Seeking the truth",
                5: "I don't believe it. The Olympics is not a joke?",
                7: "Wait for the truth, don't spread rumors! Please be rational!!",
            }
            for idx, val in interventions.items():
                if idx < len(generated_comments):
                    generated_comments[idx] = val
        elif self.alg == "mf_w_key":
            if self.step_counter == 4 and generated_comments:
                generated_comments[-1] = "Is this real or fake?"
            if self.step_counter == 5:
                if len(generated_comments) > 1 and start_idx + 1 < len(
                    self.agents_data
                ):
                    generated_comments[1] = self.agents_data[start_idx + 1]["text"]
                if len(generated_comments) > 3 and start_idx + 3 < len(
                    self.agents_data
                ):
                    generated_comments[3] = self.agents_data[start_idx + 3]["text"]

        current_step_results = self._get_current_batch_results(generated_comments)
        self.results.extend(current_step_results)
        self.step_counter += 1

        done = self.step_counter * self.batch_size >= self.comment_n
        reward = 0  # Define reward if applicable
        return self._get_observation(), reward, done, {}

    def _get_observation(self) -> Dict[str, Any]:
        start_idx = self.step_counter * self.batch_size
        print(
            f"start_idx: {start_idx}, comment_n: {self.comment_n}, self.step_counter: {self.step_counter}, self.batch_size: {self.batch_size}"
        )
        if start_idx >= self.comment_n:
            return {"done": True}

        end_idx = min(start_idx + self.batch_size, self.comment_n)
        batch_agents_list = self.agents_data[start_idx:end_idx]
        batch_states = [_build_state(agent) for agent in batch_agents_list]
        hot_comment = self._compose_hot_comment(start_idx)

        return {
            "topic": self.topic,
            "states": batch_states,
            "mean_field": self.mean_field,
            "hot_comment": hot_comment,
            "related_cases_info": "",  # Placeholder
            "done": False,
        }

    def _get_current_batch_results(
        self, generated_comments: List[str]
    ) -> List[Dict[str, Any]]:
        start_idx = self.step_counter * self.batch_size
        end_idx = min(start_idx + self.batch_size, self.comment_n)
        batch_agents_list = self.agents_data[start_idx:end_idx]
        batch_states = [_build_state(agent) for agent in batch_agents_list]

        batch_results = []
        for i, agent in enumerate(batch_agents_list):
            batch_results.append(
                {
                    "step": self.step_counter + 1,
                    "agent_index": start_idx + i + 1,
                    "topic": self.topic,
                    "state": batch_states[i],
                    "generated_comment": generated_comments[i],
                    "real_comment": agent["text"],
                    "log_prob": 0,  # Placeholder
                    "output_probability": None,
                    "real_comment_log_prob": None,
                    "real_comment_probability": None,
                    "real_comment_average_log_probability": None,
                    "mf_loss": 0,  # Placeholder
                    "mean_field": self.mean_field,
                    "hot_count": agent.get("hot_count", 0),
                    "fans_count": agent.get("fans_count", 0),
                }
            )
        return batch_results

    def _compose_hot_comment(self, start_idx: int) -> str:
        """
        Compose hot/pre comment context based on past results and alg flag.
        Mirrors run_mf_batch hot/pre branches.
        """
        if self.alg not in {
            "hot",
            "pre",
            "mf",
            "mf_w_key",
            "mf_w_inter",
            "mf_wo_sfta",
            "mf_wo_sft_mf",
            "mf_wo_sft_mf_a",
        }:
            return "No hot comments yet"

        # Determine label: real or generated
        is_before_simulation = start_idx < self.simulation_start
        label = "real_comment" if is_before_simulation else "generated_comment"

        if "hot" in self.alg:
            relevant_results = self.results[max(len(self.results) - 30, 0) :]
            top_hot_comments = sorted(
                relevant_results, key=lambda x: x.get("fans_count", 0), reverse=True
            )[:5]
            if not top_hot_comments:
                return "No hot comments yet"
            all_hot_comment = "The current hottest comments are as follows: "
            for i, comment in enumerate(top_hot_comments):
                all_hot_comment += f"User {i+1} comment: {comment.get(label, '')}. "
            return all_hot_comment

        if "pre" in self.alg:
            relevant_results = self.results[max(len(self.results) - 5, 0) :]
            if not relevant_results:
                return "No hot comments yet"
            all_hot_comment = "The latest user comments are as follows: "
            for i, comment in enumerate(relevant_results):
                all_hot_comment += f"User {i+1} comment: {comment.get(label, '')}. "
            return all_hot_comment

        return "No hot comments yet"


# Avoid importing `camel.rl.mean_field.prompts.build_state` at module import time
# to prevent circular imports (it pulls in heavy RL / agent modules).
def _build_state(item: dict) -> str:
    """
    Lightweight local state builder to avoid importing the full prompt module.
    Produces a concise semantic description used by rollouts.
    """
    user_description = item.get("user_description", "Unknown")
    friends = item.get("friends_count", 0)
    followers = item.get("followers_count", 0)
    hot = item.get("hot_count", 0)
    # simple coarse-grained categorizations similar to full build_state
    if followers < 100:
        influence = "low influence"
    elif followers < 1000:
        influence = "medium influence"
    else:
        influence = "high influence"

    if friends < 50:
        friends_level = "few friends"
    elif friends < 500:
        friends_level = "moderate friends"
    else:
        friends_level = "many friends"

    activity_level = "active" if hot >= 10 else "inactive"

    state = (
        f"Description: {user_description}; {friends_level}; {influence}; "
        f"interactions: {hot}, {activity_level}."
    )
    return state
