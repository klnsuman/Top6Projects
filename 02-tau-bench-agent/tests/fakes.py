"""Test doubles: a scripted Claude client and a scripted customer.

Everything else in the offline tests is real: tau2's airline database, tools, orchestrator and evaluator.
The fake model emits a fixed sequence of decisions (which is how we test the *harness*: gate, tracing,
history handling) without spending tokens or needing an API key.
"""
from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import List, Optional

from tau2.data_model.message import UserMessage
from tau2.user.user_simulator_base import STOP, HalfDuplexUser, UserState

_ids = itertools.count(1)


def say(text: str) -> dict:
    return {"kind": "say", "text": text}


def tool(name: str, **args) -> dict:
    return {"kind": "tool", "name": name, "args": args}


class FakeClaude:
    """Duck-types `anthropic.Anthropic()` for `client.beta.messages.create(...)`."""

    def __init__(self, script: List[dict]):
        self.script = list(script)
        self.calls: List[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        # Snapshot the request (messages are mutated later by the agent) for assertions.
        self.calls.append({**kwargs, "messages": [dict(m, content=list(m["content"])) for m in kwargs["messages"]]})
        step = self.script.pop(0) if self.script else say("Is there anything else I can help with?")
        if kwargs.get("tool_choice", {}).get("type") == "none" and step["kind"] == "tool":
            step = say("I'm unable to do that right now.")
        thinking = {"type": "thinking", "thinking": f"(scripted) next: {step.get('name', 'reply')}",
                    "signature": "sig"}
        if step["kind"] == "say":
            content, stop = [thinking, {"type": "text", "text": step["text"]}], "end_turn"
        else:
            content = [thinking, {"type": "tool_use", "id": f"toolu_{next(_ids):04d}", "name": step["name"],
                                  "input": step["args"]}]
            stop = "tool_use"
        usage = SimpleNamespace(input_tokens=120, output_tokens=40, cache_read_input_tokens=3000,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(content=content, stop_reason=stop, usage=usage, model=kwargs["model"],
                               stop_details=None)


class ScriptedUser(HalfDuplexUser):
    """A customer that says fixed lines in order, then ###STOP###."""

    def __init__(self, lines: List[str]):
        super().__init__(instructions="scripted", tools=None)
        self.lines = list(lines)

    def get_init_state(self, message_history: Optional[list] = None) -> UserState:
        return UserState(system_messages=[], messages=list(message_history or []))

    @classmethod
    def is_stop(cls, message: UserMessage) -> bool:
        return bool(message.content) and STOP in message.content

    def set_seed(self, seed: int) -> None:
        pass

    def generate_next_message(self, message, state):
        text = self.lines.pop(0) if self.lines else STOP
        msg = UserMessage(role="user", content=text)
        state.messages.append(msg)
        return msg, state
