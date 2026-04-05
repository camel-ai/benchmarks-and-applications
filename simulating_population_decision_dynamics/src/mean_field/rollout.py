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
from typing import List
import asyncio
from camel.agents import ChatAgent
from camel.environments.weibo_mean_field_env import WeiboMeanFieldEnv
from camel.rl.mean_field.prompts import build_prompt, calculate_mean_field
from camel.rl.mean_field.types import MeanFieldStep


class Rollout:
    """
    Manages a single rollout episode in the Weibo mean-field simulation.
    """

    def __init__(
        self,
        actor: ChatAgent,
        mean_field_agent: ChatAgent,
        env: WeiboMeanFieldEnv,
    ):
        self.actor = actor
        self.mean_field_agent = mean_field_agent
        self.env = env


async def run_rollout(rollout: Rollout) -> List[MeanFieldStep]:
    """
    Executes a single episode of the Weibo mean-field simulation.
    """
    trace: List[MeanFieldStep] = []
    obs = rollout.env.reset()
    rollout.actor.reset()
    rollout.mean_field_agent.reset()

    while not obs.get("done", False):
        current_states = obs["states"]
        pre_mean_field = obs["mean_field"]
        batch_prompts = [
            build_prompt(
                state=st,
                topic=obs["topic"],
                hot_comment=obs["hot_comment"],
                mean_field=pre_mean_field,
                related_cases_info=obs["related_cases_info"],
                alg=rollout.env.alg,
                model_type=rollout.actor.model_type.value,
            )
            for st in current_states
        ]

        # Actor generates comments
        actor_responses = await asyncio.gather(
            *[rollout.actor.astep(prompt) for prompt in batch_prompts]
        )
        generated_comments = [resp.msg.content.strip() for resp in actor_responses]

        # Evaluate output probabilities/logprobs for bookkeeping
        response_probabilities = [
            rollout.actor.evaluate_response_probability(resp)
            for resp in actor_responses
        ]

        # Environment steps
        obs, _, done, _ = rollout.env.step(generated_comments)
        latest_records = rollout.env.results[-len(generated_comments) :]
        if generated_comments:
            for record, stats in zip(latest_records, response_probabilities):
                if not stats:
                    continue
                record["log_prob"] = stats["log_probability"]
                record["output_probability"] = stats["probability"]
            # Log the prompts used for reference scoring to debug identical log_prob
            reference_probabilities = await asyncio.gather(
                *[
                    rollout.actor.evaluate_reference_probability(
                        prompt=prompt,
                        reference_response=record["real_comment"],
                    )
                    for prompt, record in zip(batch_prompts, latest_records)
                ]
            )
            for record, stats in zip(latest_records, reference_probabilities):
                if not stats:
                    continue
                # logger.info(f"Reference stats: {stats}")
                record["real_comment_log_prob"] = stats["log_probability"]
                record["real_comment_probability"] = stats["probability"]
                record["real_comment_average_log_probability"] = stats[
                    "average_log_probability"
                ]

        if done:
            break
        # Update mean field
        if "mf" in rollout.env.alg:
            new_mean_field, _ = await calculate_mean_field(
                topic=rollout.env.topic,
                states=current_states,
                actions=generated_comments,
                pre_mean_field=pre_mean_field,
                model=rollout.mean_field_agent,
            )
            rollout.env.mean_field = new_mean_field
            # Update mean field so the next round of prompts can see the latest mean field
            obs["mean_field"] = new_mean_field

        # Record latest batch
        trace.extend(MeanFieldStep(**record) for record in latest_records)

        if done:
            break

    return trace
