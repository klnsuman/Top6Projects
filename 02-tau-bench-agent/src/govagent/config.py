"""Every tunable knob in one place. Override any field with an env var: GOVAGENT_<FIELD>."""
from __future__ import annotations

import os
from dataclasses import dataclass, fields


@dataclass
class AgentConfig:
    # ---- model ----
    model: str = "claude-opus-5-5"
    effort: str = "medium"            # low | medium | high | xhigh | max (Opus 5.5 default is medium)
    max_tokens: int = 16000           # per model call; non-streaming, so keep it under SDK timeouts
    show_thinking: bool = True        # thinking display "summarized" -> reasoning summaries land in traces
    refusal_fallback: bool = True     # server-side fallback if the model declines on safety grounds

    # ---- loop limits ----
    max_internal_steps: int = 6       # model calls per agent turn (blocked / invalid calls re-plan inside a turn)
    max_blocked_per_turn: int = 3     # after this many gate denials in one turn, force a text reply

    # ---- governance ----
    gate_mode: str = "enforce"        # off | enforce | shadow (evaluate + log, never block)
    approver: str = "auto"            # auto | human | human_on_risk | deny_all
    risk_amount_threshold: float = 500.0  # human_on_risk: escalate money movements above this

    # ---- observability ----
    trace_dir: str = "traces"
    trace_content: bool = True        # put prompts / thinking summaries / tool args in spans

    @classmethod
    def from_env(cls, **overrides) -> "AgentConfig":
        cfg = cls()
        for f in fields(cls):
            raw = os.getenv(f"GOVAGENT_{f.name.upper()}")
            if raw is None:
                continue
            cur = getattr(cfg, f.name)
            if isinstance(cur, bool):
                setattr(cfg, f.name, raw.lower() in ("1", "true", "yes", "on"))
            else:
                setattr(cfg, f.name, type(cur)(raw))
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg


# $ per 1M tokens: (input, output, cache_read, cache_write_5m). Update from the pricing page if they change.
PRICING = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


def cost_usd(model: str, usage: dict) -> float:
    p = PRICING.get(model)
    if not p:
        return 0.0
    return (usage.get("input_tokens", 0) * p[0] + usage.get("output_tokens", 0) * p[1]
            + usage.get("cache_read_input_tokens", 0) * p[2]
            + usage.get("cache_creation_input_tokens", 0) * p[3]) / 1e6
