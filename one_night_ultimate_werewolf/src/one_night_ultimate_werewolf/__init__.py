__all__ = [
    "JudgeAgent",
    "MultiAgentPlayer",
    "OnuwEnvAdapter",
    "SingleAgentPlayer",
]


def __getattr__(name: str):
    if name in {"JudgeAgent", "MultiAgentPlayer", "SingleAgentPlayer"}:
        from .agents import JudgeAgent, MultiAgentPlayer, SingleAgentPlayer

        return {
            "JudgeAgent": JudgeAgent,
            "MultiAgentPlayer": MultiAgentPlayer,
            "SingleAgentPlayer": SingleAgentPlayer,
        }[name]
    if name == "OnuwEnvAdapter":
        from .env_adapter import OnuwEnvAdapter

        return OnuwEnvAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
