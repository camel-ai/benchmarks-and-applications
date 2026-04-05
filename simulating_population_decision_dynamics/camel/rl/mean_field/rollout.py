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
from loguru import logger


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
        logger.info(
            f"[Batch {rollout.env.step_counter+1}] pre_mean_field: {pre_mean_field}"
        )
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
        logger.debug("Sample prompt: {}", batch_prompts[0] if batch_prompts else "")

        from camel.messages import BaseMessage
        from camel.responses import ChatAgentResponse

        # Actor generates comments
        async def stateless_generate(prompt_str: str) -> ChatAgentResponse:
            msg = BaseMessage.make_user_message(role_name="user", content=prompt_str)
            response = await rollout.actor.model_backend.arun(
                messages=[
                    rollout.actor.system_message.to_openai_system_message(),
                    msg.to_openai_user_message(),
                ]
            )
            if hasattr(response, "msg") and getattr(response.msg, "content", None):
                return ChatAgentResponse(
                    msgs=[response.msg],
                    terminated=False,
                    info=getattr(response, "info", {}),
                )

            choices = getattr(response, "choices", None) or []
            content = ""
            if choices:
                message = getattr(choices[0], "message", None)
                if message is not None:
                    raw_content = getattr(message, "content", "")
                    if isinstance(raw_content, str):
                        content = raw_content
                    elif isinstance(raw_content, list):
                        text_parts: List[str] = []
                        for item in raw_content:
                            if isinstance(item, dict) and item.get("type") == "text":
                                text_parts.append(str(item.get("text", "")))
                            else:
                                text_parts.append(str(item))
                        content = "\n".join(part for part in text_parts if part).strip()

            assistant_msg = BaseMessage.make_assistant_message(
                role_name="assistant",
                content=content,
                meta_dict=None,
            )
            return ChatAgentResponse(msgs=[assistant_msg], terminated=False, info={})

        actor_responses = await asyncio.gather(
            *[stateless_generate(prompt) for prompt in batch_prompts]
        )
        generated_comments = [resp.msg.content.strip() for resp in actor_responses]
        # logger.info(f"Generated comments: {generated_comments}")

        # Evaluate output probabilities/logprobs for bookkeeping
        response_probabilities = []
        for resp in actor_responses:
            try:
                response_probabilities.append(
                    rollout.actor.evaluate_response_probability(resp)
                )
            except Exception as exc:
                logger.warning(
                    "Skip response probability due to incompatible logprobs format: {}",
                    exc,
                )
                response_probabilities.append(None)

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
            for idx, (prompt, record) in enumerate(zip(batch_prompts, latest_records)):
                logger.info(
                    f"[RefScore prompt {idx}] prompt_snippet={prompt[:200]!r} | real_comment={record['real_comment']!r}"
                )
            reference_probabilities = await asyncio.gather(
                *[
                    rollout.actor.evaluate_reference_probability(
                        prompt=prompt,
                        reference_response=record["real_comment"],
                    )
                    for prompt, record in zip(batch_prompts, latest_records)
                ]
            )
            # logger.info(f"Reference probabilities: {reference_probabilities}")
            for record, stats in zip(latest_records, reference_probabilities):
                if not stats:
                    continue
                # logger.info(f"Reference stats: {stats}")
                record["real_comment_log_prob"] = stats["log_probability"]
                record["real_comment_probability"] = stats["probability"]
                record["real_comment_average_log_probability"] = stats[
                    "average_log_probability"
                ]

        # Always persist the current batch before terminating this episode.
        trace.extend(MeanFieldStep(**record) for record in latest_records)

        if done:
            break
        # Update mean field
        if "mf" in rollout.env.alg or "stateless" in rollout.env.alg:
            new_mean_field, _ = await calculate_mean_field(
                topic=rollout.env.topic,
                states=current_states,
                actions=generated_comments,
                pre_mean_field=pre_mean_field,
                model=rollout.mean_field_agent,
            )
            rollout.env.mean_field = new_mean_field
            # Expose updated mean field to the next round's prompt
            obs["mean_field"] = new_mean_field
            logger.info(
                f"[Batch {rollout.env.step_counter}] updated_mean_field: {new_mean_field}"
            )

    return trace
