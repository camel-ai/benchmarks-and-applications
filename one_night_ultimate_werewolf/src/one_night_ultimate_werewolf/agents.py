from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type

from camel.agents import ChatAgent
from camel.models import ModelFactory

from .prompts import (
    JUDGE_SYSTEM_PROMPT,
    MULTI_ANALYST_SYSTEM_PROMPT,
    MULTI_CRITIC_SYSTEM_PROMPT,
    MULTI_SPEAKER_SYSTEM_PROMPT,
    MULTI_STRATEGIST_SYSTEM_PROMPT,
    SINGLE_PLAYER_SYSTEM_PROMPT,
    format_prompt,
)
from .schemas import (
    AnalystOutput,
    CriticOutput,
    DaySpeechAction,
    NightRobberAction,
    NightSeerAction,
    NightTroublemakerAction,
    StrategistOutput,
    VoteAction,
)
from .utils import merge_unique


def _build_model(
    model_platform: str,
    model_type: str,
    model_config: Dict[str, Any],
):
    return ModelFactory.create(
        model_platform=model_platform,
        model_type=model_type,
        model_config_dict=model_config,
    )


def _usage_from_response(response: Any) -> Dict[str, int]:
    usage = {}
    if response and response.info:
        usage = response.info.get("usage") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
        "completion_tokens": usage.get("completion_tokens", 0) or 0,
        "total_tokens": usage.get("total_tokens", 0) or 0,
    }


def _safe_step(
    agent: ChatAgent,
    prompt: str,
    response_format: Optional[Type[Any]] = None,
) -> Tuple[Optional[Any], Dict[str, int]]:
    try:
        if response_format is None:
            response = agent.step(prompt)
        else:
            response = agent.step(prompt, response_format=response_format)
        return response, _usage_from_response(response)
    except Exception:
        return None, {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }


def _parse_response(response: Any, model_cls: Type[Any]) -> Any:
    if response and response.msg and response.msg.parsed:
        return response.msg.parsed
    if response and response.msg and response.msg.content:
        return model_cls.model_validate(json.loads(response.msg.content))
    raise ValueError("Empty or invalid LLM response.")


def _fallback_action(phase: str, legal_actions: Dict[str, Any]) -> Dict[str, Any]:
    if phase == "Night->Seer":
        targets = legal_actions.get("valid_targets") or ["role pool"]
        return {"action_type": "seer_check", "player": targets[0]}
    if phase == "Night->Robber":
        return {"action_type": "robber_switch", "switch": False}
    if phase == "Night->Troublemaker":
        return {"action_type": "troublemaker_swap", "swap": False}
    if phase == "Day":
        return {
            "action_type": "speech",
            "speech": "I do not have strong evidence yet.",
            "vote_intent": "unknown",
        }
    if phase == "Voting":
        targets = legal_actions.get("valid_targets") or [""]
        return {"action_type": "vote", "player": targets[0]}
    return {"action_type": "noop"}


def _format_messages(messages: List[Dict[str, Any]]) -> str:
    return "\n".join(
        f"[t{msg.get('turn')}] {msg.get('agent_name')}: {msg.get('content')}"
        for msg in messages
    )


def _build_base_prompt(observation: Dict[str, Any], language: str) -> str:
    return (
        f"Language: {language}\n"
        f"Player: {observation.get('player_id')}\n"
        f"Role (initial): {observation.get('player_role')}\n"
        f"Phase: {observation.get('phase')}\n"
        f"Round: {observation.get('round_index')}\n"
        f"Visible Messages:\n{_format_messages(observation.get('visible_messages', []))}\n"
        f"Legal Actions:\n{observation.get('legal_actions', {})}\n"
    )


def _select_vote_target(
    vote_intent: Optional[str], legal_actions: Dict[str, Any]
) -> str:
    valid = legal_actions.get("valid_targets") or []
    if vote_intent and vote_intent in valid:
        return vote_intent
    return valid[0] if valid else ""


@dataclass
class WorkMemory:
    summary: str = ""
    suspects: List[str] = field(default_factory=list)
    goals: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def update_from_analyst(self, analyst_out: AnalystOutput) -> None:
        if analyst_out.state_summary:
            self.summary = analyst_out.state_summary
        self.suspects = merge_unique(
            self.suspects,
            [item.player for item in analyst_out.top_suspects if item.player],
        )
        self.notes = merge_unique(self.notes, analyst_out.key_questions)
        self.notes = merge_unique(
            self.notes,
            [
                f"Inconsistency: {item.issue}"
                for item in analyst_out.inconsistencies
                if item.issue
            ],
        )

    def update_from_strategist(self, strategist_out: StrategistOutput) -> None:
        if strategist_out.strategic_goal:
            self.goals = merge_unique(self.goals, [strategist_out.strategic_goal])
        self.risks = merge_unique(self.risks, strategist_out.risk_notes)

    def update_from_critic(self, critic_out: CriticOutput) -> None:
        self.risks = merge_unique(
            self.risks,
            [item.risk for item in critic_out.main_risks if item.risk],
        )
        self.notes = merge_unique(self.notes, critic_out.must_avoid)

    def to_prompt(self) -> str:
        return (
            f"Memory Summary: {self.summary}\n"
            f"Suspects: {', '.join(self.suspects)}\n"
            f"Goals: {', '.join(self.goals)}\n"
            f"Risks: {', '.join(self.risks)}\n"
            f"Notes: {', '.join(self.notes)}\n"
        )


class SingleAgentPlayer:
    def __init__(
        self,
        player_id: str,
        model_platform: str,
        model_type: str,
        model_config: Dict[str, Any],
        language: str = "English",
        system_prompt: Optional[str] = None,
    ):
        self.player_id = player_id
        self.language = language
        prompt = format_prompt(system_prompt or SINGLE_PLAYER_SYSTEM_PROMPT, language)
        self.agent = ChatAgent(
            system_message=prompt,
            model=_build_model(model_platform, model_type, model_config),
        )

    def reset(self) -> None:
        self.agent.reset()

    def _act_structured(
        self,
        observation: Dict[str, Any],
        response_cls: Type[Any],
        task_text: str,
    ) -> Tuple[Dict[str, Any], Dict[str, int]]:
        phase = observation.get("phase")
        legal_actions = observation.get("legal_actions", {})
        prompt = (
            _build_base_prompt(observation, self.language)
            + task_text
            + f"Respond with JSON matching {response_cls.__name__}.\n"
        )
        response, usage = _safe_step(
            self.agent, prompt, response_format=response_cls
        )
        if response is None:
            return _fallback_action(phase, legal_actions), usage
        try:
            return _parse_response(response, response_cls).model_dump(), usage
        except Exception:
            return _fallback_action(phase, legal_actions), usage

    def act(
        self, observation: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, int]]:
        phase = observation.get("phase")
        if phase == "Night->Seer":
            return self._act_structured(
                observation,
                NightSeerAction,
                "Task: choose one target player or 'role pool'.\n",
            )
        if phase == "Night->Robber":
            return self._act_structured(
                observation,
                NightRobberAction,
                "Task: decide whether to switch and with whom.\n",
            )
        if phase == "Night->Troublemaker":
            return self._act_structured(
                observation,
                NightTroublemakerAction,
                "Task: decide whether to swap two other players.\n",
            )
        if phase == "Day":
            return self._act_structured(
                observation,
                DaySpeechAction,
                "Task: produce one public speech and a vote intent.\n",
            )
        if phase == "Voting":
            return self._act_structured(
                observation,
                VoteAction,
                "Task: output final vote target.\n",
            )
        return _fallback_action(phase, observation.get("legal_actions", {})), {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }


class MultiAgentPlayer:
    def __init__(
        self,
        player_id: str,
        model_platform: str,
        model_type: str,
        model_config: Dict[str, Any],
        language: str = "English",
        strategist_prompt: Optional[str] = None,
        analyst_prompt: Optional[str] = None,
        critic_prompt: Optional[str] = None,
        speaker_prompt: Optional[str] = None,
    ):
        self.player_id = player_id
        self.language = language
        self.memory = WorkMemory()
        model = _build_model(model_platform, model_type, model_config)
        self.analyst = ChatAgent(
            system_message=format_prompt(
                analyst_prompt or MULTI_ANALYST_SYSTEM_PROMPT, language
            ),
            model=model,
        )
        self.strategist = ChatAgent(
            system_message=format_prompt(
                strategist_prompt or MULTI_STRATEGIST_SYSTEM_PROMPT, language
            ),
            model=model,
        )
        self.critic = ChatAgent(
            system_message=format_prompt(
                critic_prompt or MULTI_CRITIC_SYSTEM_PROMPT, language
            ),
            model=model,
        )
        self.speaker = ChatAgent(
            system_message=format_prompt(
                speaker_prompt or MULTI_SPEAKER_SYSTEM_PROMPT, language
            ),
            model=model,
        )
        self.night_agent = ChatAgent(
            system_message=format_prompt(SINGLE_PLAYER_SYSTEM_PROMPT, language),
            model=model,
        )

    def reset(self) -> None:
        self.memory = WorkMemory()
        self.analyst.reset()
        self.strategist.reset()
        self.critic.reset()
        self.speaker.reset()
        self.night_agent.reset()

    def _night_act(
        self, observation: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, int]]:
        phase = observation.get("phase")
        single = SingleAgentPlayer(
            player_id=self.player_id,
            model_platform="stub",
            model_type="stub",
            model_config={},
            language=self.language,
        )
        single.agent = self.night_agent
        return single.act(observation)

    def _select_vote_intent(
        self,
        analyst_out: AnalystOutput,
        strategist_out: StrategistOutput,
        critic_out: CriticOutput,
    ) -> Optional[str]:
        if critic_out.recommended_vote:
            return critic_out.recommended_vote
        if strategist_out.proposed_vote:
            return strategist_out.proposed_vote
        if analyst_out.top_suspects:
            return analyst_out.top_suspects[0].player
        return None

    def _run_pipeline(
        self, observation: Dict[str, Any]
    ) -> Tuple[str, Optional[str], Dict[str, int]]:
        base_prompt = _build_base_prompt(observation, self.language)
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        analyst_prompt = (
            base_prompt
            + self.memory.to_prompt()
            + "Role: Analyst. Analyze evidence and summarize the state.\n"
            + "Respond with JSON matching AnalystOutput.\n"
        )
        analyst_resp, step_usage = _safe_step(
            self.analyst, analyst_prompt, response_format=AnalystOutput
        )
        try:
            analyst_out = _parse_response(analyst_resp, AnalystOutput)
        except Exception:
            analyst_out = AnalystOutput(state_summary="")
        self.memory.update_from_analyst(analyst_out)
        for key in usage:
            usage[key] += step_usage[key]
        analyst_json = json.dumps(analyst_out.model_dump(), ensure_ascii=False)

        strategist_prompt = (
            base_prompt
            + self.memory.to_prompt()
            + f"Analyst JSON:\n{analyst_json}\n"
            + "Role: Strategist. Propose a high-level plan and vote intent.\n"
            + "Respond with JSON matching StrategistOutput.\n"
        )
        strategist_resp, step_usage = _safe_step(
            self.strategist,
            strategist_prompt,
            response_format=StrategistOutput,
        )
        try:
            strategist_out = _parse_response(strategist_resp, StrategistOutput)
        except Exception:
            strategist_out = StrategistOutput(
                strategic_goal="",
                stance="neutral_probe",
                target_player="",
                core_story="",
            )
        self.memory.update_from_strategist(strategist_out)
        for key in usage:
            usage[key] += step_usage[key]
        strategist_json = json.dumps(
            strategist_out.model_dump(), ensure_ascii=False
        )

        critic_prompt = (
            base_prompt
            + self.memory.to_prompt()
            + f"Analyst JSON:\n{analyst_json}\n"
            + f"Strategist JSON:\n{strategist_json}\n"
            + "Role: Critic. Challenge weak points and suggest fixes.\n"
            + "Respond with JSON matching CriticOutput.\n"
        )
        critic_resp, step_usage = _safe_step(
            self.critic, critic_prompt, response_format=CriticOutput
        )
        try:
            critic_out = _parse_response(critic_resp, CriticOutput)
        except Exception:
            critic_out = CriticOutput(risk_score=0)
        self.memory.update_from_critic(critic_out)
        for key in usage:
            usage[key] += step_usage[key]
        critic_json = json.dumps(critic_out.model_dump(), ensure_ascii=False)

        speaker_prompt = (
            base_prompt
            + self.memory.to_prompt()
            + f"Analyst JSON:\n{analyst_json}\n"
            + f"Strategist JSON:\n{strategist_json}\n"
            + f"Critic JSON:\n{critic_json}\n"
            + "Role: Speaker. Produce the final public speech.\n"
        )
        speaker_resp, step_usage = _safe_step(self.speaker, speaker_prompt)
        for key in usage:
            usage[key] += step_usage[key]
        speech = ""
        if speaker_resp and speaker_resp.msg and speaker_resp.msg.content:
            speech = speaker_resp.msg.content.strip()
        return speech, self._select_vote_intent(analyst_out, strategist_out, critic_out), usage

    def act(
        self, observation: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, int]]:
        phase = observation.get("phase")
        legal_actions = observation.get("legal_actions", {})
        if phase in {"Night->Seer", "Night->Robber", "Night->Troublemaker"}:
            return self._night_act(observation)
        if phase == "Day":
            try:
                speech, vote_intent, usage = self._run_pipeline(observation)
                return (
                    DaySpeechAction(
                        speech=speech or "I do not have strong evidence yet.",
                        vote_intent=vote_intent or "unknown",
                    ).model_dump(),
                    usage,
                )
            except Exception:
                return _fallback_action(phase, legal_actions), {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
        if phase == "Voting":
            try:
                _, vote_intent, usage = self._run_pipeline(observation)
                return (
                    VoteAction(
                        player=_select_vote_target(vote_intent, legal_actions)
                    ).model_dump(),
                    usage,
                )
            except Exception:
                return _fallback_action(phase, legal_actions), {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
        return _fallback_action(phase, legal_actions), {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }


class JudgeAgent:
    def __init__(
        self,
        model_platform: str,
        model_type: str,
        model_config: Dict[str, Any],
        language: str = "English",
        system_prompt: Optional[str] = None,
    ):
        prompt = format_prompt(system_prompt or JUDGE_SYSTEM_PROMPT, language)
        self.agent = ChatAgent(
            system_message=prompt,
            model=_build_model(model_platform, model_type, model_config),
        )

    def reset(self) -> None:
        self.agent.reset()
