"""GovernedReActAgent: a stateful ReAct agent on Claude, plugged into tau2-bench as a half-duplex agent.

One call to generate_next_message() = one agent turn. Inside a turn the agent loops:

    Reason   Claude thinks (adaptive thinking; summaries kept for the trace)
    Act      it either replies to the customer (turn ends) or proposes ONE tool call
    Govern   READ calls go straight out; WRITE calls must pass the sign-off gate first
    Observe  allowed calls are returned to the tau2 orchestrator, which runs them against the real
             domain database and hands the result back on the next turn.
             Blocked / invalid calls never leave the agent: their "NOT EXECUTED" result goes straight back
             to Claude and the loop re-plans (bounded by max_internal_steps / max_blocked_per_turn).

The conversation history is kept in Claude's native format and only ever appended to, so thinking
blocks are passed back unchanged and the cached prefix stays valid turn after turn.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import anthropic
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import (AssistantMessage, Message, MultiToolMessage, ToolCall, ToolMessage,
                                     UserMessage)

from .config import AgentConfig, cost_usd
from .governance.gate import AuditLog, Gate, make_approver
from .governance.trajectory import events_from_history
from .tools import index_tools, to_claude_tools, tool_kind, validate_args
from .tracing.otel import clip, setup_tracing, tracer

HARNESS_PREFIX = "[harness]"   # marks text the harness (not the customer) adds; the gate ignores it

AGENT_INSTRUCTION = """\
You are a customer service agent. Help the user according to the <policy> below.
In each turn you either send a message to the user or make exactly one tool call, never both.
State-changing tool calls go through a governance gate that checks them against the policy before they run.
If a call comes back "ACTION NOT EXECUTED", nothing changed: read the reasons, then gather what is missing,
ask for confirmation, or tell the user plainly why the request cannot be done."""

SYSTEM_PROMPT = "<instructions>\n{instruction}\n</instructions>\n<policy>\n{policy}\n</policy>"

FALLBACK_TEXT = ("I'm sorry, I can't complete that request right now. "
                 "Is there anything else I can help you with?")


def detect_domain(tool_names: set) -> str:
    for marker, domain in (("book_reservation", "airline"), ("cancel_pending_order", "retail"),
                           ("refuel_data", "telecom")):
        if marker in tool_names:
            return domain
    return "unknown"


def policy_clock(policy: str) -> Optional[datetime]:
    """Domain policies fix "now" (e.g. 2024-05-15 15:00 for airline); time rules must use it."""
    m = re.search(r"current time is (\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?)", policy)
    if not m:
        return None
    s = m.group(1)
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S" if s.count(":") == 2 else "%Y-%m-%d %H:%M")


class AgentState:
    def __init__(self, messages: List[dict], session_span):
        self.messages = messages                 # Claude-format history, append-only
        self.session_span = session_span
        self.turn = 0
        self.pending: Dict[str, tuple] = {}      # tool_use_id -> (name, emitted_at)
        self.stats = {"model_calls": 0, "tool_calls": 0, "writes_allowed": 0, "writes_blocked": 0,
                      "invalid_calls": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0,
                      "cache_read_tokens": 0}


def _block(b: Any, key: str, default=None):
    return b.get(key, default) if isinstance(b, dict) else getattr(b, key, default)


class GovernedReActAgent(HalfDuplexAgent[AgentState]):
    def __init__(self, tools, domain_policy: str, llm: Optional[str] = None, llm_args: Optional[dict] = None,
                 task=None, config: Optional[AgentConfig] = None, client=None, approver_ask=None, **_):
        super().__init__(tools=tools, domain_policy=domain_policy)
        overrides = {"model": llm.split("/", 1)[-1]} if llm else {}   # tau2 may pass "anthropic/<model>"
        overrides.update({k: v for k, v in (llm_args or {}).items() if hasattr(AgentConfig, k)})
        self.cfg = config or AgentConfig.from_env(**overrides)
        self.client = client or anthropic.Anthropic(max_retries=4)
        self.task_id = str(getattr(task, "id", "") or "")
        self.tools_by_name = index_tools(tools)
        self.claude_tools = to_claude_tools(tools)
        self.kinds = {t.name: tool_kind(t) for t in tools}
        self.domain = detect_domain(set(self.tools_by_name))
        self.system = SYSTEM_PROMPT.format(instruction=AGENT_INSTRUCTION, policy=domain_policy)
        self.trace_path = setup_tracing(self.cfg.trace_dir)
        self.gate = Gate(self.domain, {n for n, k in self.kinds.items() if k == "write"}, self.cfg.gate_mode,
                         make_approver(self.cfg.approver, approver_ask), policy_clock(domain_policy),
                         self.cfg.risk_amount_threshold, AuditLog(Path(self.cfg.trace_dir) / "audit.jsonl"))

    # ------------------------------------------------------------------ tau2 interface
    def get_init_state(self, message_history: Optional[List[Message]] = None) -> AgentState:
        span = tracer().start_span("agent.session", attributes={
            "task.id": self.task_id, "domain": self.domain, "gen_ai.request.model": self.cfg.model,
            "agent.effort": self.cfg.effort, "gate.mode": self.cfg.gate_mode, "gate.approver": self.cfg.approver})
        state = AgentState([], span)
        for m in message_history or []:
            self._ingest(m, state, record=False)
        if state.messages and state.messages[0]["role"] == "assistant":
            # tau2 seeds the agent's greeting ("Hi! How can I help you today?") as history; the Messages API
            # conversation must open with a user turn, so the harness adds one the gate knows to ignore.
            state.messages.insert(0, {"role": "user", "content": [
                {"type": "text", "text": f"{HARNESS_PREFIX} A customer has connected."}]})
        return state

    def generate_next_message(self, message: ValidAgentInputMessage, state: AgentState):
        state.turn += 1
        ctx = trace.set_span_in_context(state.session_span)
        with tracer().start_as_current_span("agent.turn", context=ctx, attributes={
                "turn": state.turn, "input.kind": type(message).__name__, "task.id": self.task_id}) as span:
            self._ingest(message, state, record=True)
            out, usage = self._react_loop(state)
            span.set_attribute("output.kind", "tool_call" if out.tool_calls else "text")
            out.cost = round(usage["cost_usd"], 6)
            out.usage = usage
            return out, state

    def stop(self, message: Optional[ValidAgentInputMessage] = None, state: Optional[AgentState] = None) -> None:
        if state is None or state.session_span is None:
            return
        for k, v in state.stats.items():
            state.session_span.set_attribute(f"stats.{k}", v)
        state.session_span.end()
        state.session_span = None

    # ------------------------------------------------------------------ the loop
    def _react_loop(self, state: AgentState):
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                 "cache_creation_input_tokens": 0, "cost_usd": 0.0, "model_calls": 0}
        blocked = 0
        for step in range(self.cfg.max_internal_steps):
            allow_tools = blocked < self.cfg.max_blocked_per_turn
            resp = self._call_model(state, step, allow_tools, usage)

            if resp.stop_reason == "refusal":
                return self._say(state, FALLBACK_TEXT), usage
            content = list(resp.content)
            tool_uses = [b for b in content if _block(b, "type") == "tool_use"]
            text = "".join(_block(b, "text", "") for b in content if _block(b, "type") == "text").strip()
            state.messages.append({"role": "assistant", "content": content})

            if not tool_uses:
                if text:
                    return AssistantMessage(role="assistant", content=text), usage
                self._append_user(state, [{"type": "text", "text": f"{HARNESS_PREFIX} Your last reply was empty. "
                                           "Reply to the customer or call one tool."}])
                continue

            tu = tool_uses[0]   # parallel tool use is disabled; policy allows one call at a time
            name, args, tid = _block(tu, "name"), dict(_block(tu, "input") or {}), _block(tu, "id")
            for extra in tool_uses[1:]:     # defensive: answer any extra call so the history stays valid
                self._tool_error(state, _block(extra, "id"), "Not executed: make one tool call at a time.")
            err = ("Unknown tool " + name) if name not in self.tools_by_name else \
                validate_args(self.tools_by_name[name], args)
            if err:
                state.stats["invalid_calls"] += 1
                self._tool_error(state, tid, err + " Fix the arguments and try again.")
                continue

            if self.kinds.get(name) == "write":
                decision = self._govern(state, name, args)
                if not decision.allowed:
                    blocked += 1
                    state.stats["writes_blocked"] += 1
                    self._tool_error(state, tid, decision.feedback_for_model())
                    continue
                state.stats["writes_allowed"] += 1

            state.stats["tool_calls"] += 1
            state.pending[tid] = (name, time.perf_counter())
            return AssistantMessage(role="assistant", content=None,
                                    tool_calls=[ToolCall(id=tid, name=name, arguments=args)]), usage

        # Step budget exhausted inside one turn: answer without tools rather than loop forever.
        resp = self._call_model(state, self.cfg.max_internal_steps, False, usage)
        text = "".join(_block(b, "text", "") for b in resp.content if _block(b, "type") == "text").strip()
        state.messages.append({"role": "assistant", "content": list(resp.content)})
        return AssistantMessage(role="assistant", content=text or FALLBACK_TEXT), usage

    def _govern(self, state: AgentState, name: str, args: dict):
        # Exclude the assistant message that holds this very call: confirmation must come before it.
        events = [e for e in events_from_history(state.messages[:-1])
                  if not (e.kind == "user_text" and e.text.startswith(HARNESS_PREFIX))]
        with tracer().start_as_current_span("governance.gate", attributes={
                "tool.name": name, "tool.args": json.dumps(args, sort_keys=True)}) as span:
            trace_id = f"{span.get_span_context().trace_id:032x}"
            d = self.gate.review(name, args, events, self.task_id, trace_id)
            span.set_attributes({
                "gate.allowed": d.allowed, "gate.stage": d.stage, "gate.approver": d.approver,
                "gate.risk": d.risk, "gate.would_block": d.would_block, "gate.latency_ms": d.latency_ms,
                "gate.reasons": json.dumps(d.reasons),
                "gate.checks": json.dumps([{"rule": c.rule_id, "ok": c.ok, "sev": c.severity, "msg": c.message}
                                           for c in d.checks])})
            if not d.allowed:
                span.set_status(Status(StatusCode.ERROR, "blocked"))
            return d

    # ------------------------------------------------------------------ model call
    def _call_model(self, state: AgentState, step: int, allow_tools: bool, usage: dict):
        kwargs = dict(
            model=self.cfg.model, max_tokens=self.cfg.max_tokens,
            system=[{"type": "text", "text": self.system}], tools=self.claude_tools, messages=state.messages,
            thinking={"type": "adaptive", "display": "summarized" if self.cfg.show_thinking else "omitted"},
            output_config={"effort": self.cfg.effort},
            tool_choice={"type": "auto", "disable_parallel_tool_use": True} if allow_tools else {"type": "none"},
            cache_control={"type": "ephemeral"},   # auto-cache: policy + tools + history prefix
        )
        if self.cfg.refusal_fallback:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")

        with tracer().start_as_current_span("agent.step", attributes={
                "step": step, "tools.allowed": allow_tools, "gen_ai.request.model": self.cfg.model}) as span:
            t0 = time.perf_counter()
            try:
                resp = self.client.beta.messages.create(**kwargs)
            except anthropic.APIError as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, type(e).__name__))
                raise
            u = resp.usage
            call_usage = {"input_tokens": u.input_tokens or 0, "output_tokens": u.output_tokens or 0,
                          "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                          "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}
            cost = cost_usd(self.cfg.model, call_usage)
            for k, v in call_usage.items():
                usage[k] += v
            usage["cost_usd"] += cost
            usage["model_calls"] += 1
            st = state.stats
            st["model_calls"] += 1
            st["cost_usd"] = round(st["cost_usd"] + cost, 6)
            st["input_tokens"] += call_usage["input_tokens"] + call_usage["cache_read_input_tokens"] \
                + call_usage["cache_creation_input_tokens"]
            st["output_tokens"] += call_usage["output_tokens"]
            st["cache_read_tokens"] += call_usage["cache_read_input_tokens"]

            blocks = list(resp.content)
            tool = next((b for b in blocks if _block(b, "type") == "tool_use"), None)
            attrs = {"stop_reason": str(resp.stop_reason), "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                     "cost_usd": round(cost, 6), "gen_ai.response.model": str(getattr(resp, "model", "")),
                     "fallback_used": any(_block(b, "type") == "fallback" for b in blocks),
                     **{f"usage.{k}": v for k, v in call_usage.items()}}
            if tool is not None:
                attrs["action"] = f"tool:{_block(tool, 'name')}"
            else:
                attrs["action"] = "reply"
            if self.cfg.trace_content:
                thinking = " ".join(_block(b, "thinking", "") or "" for b in blocks if _block(b, "type") == "thinking")
                text = " ".join(_block(b, "text", "") for b in blocks if _block(b, "type") == "text")
                attrs["reasoning.summary"] = clip(thinking)
                attrs["output.text"] = clip(text)
                if tool is not None:
                    attrs["tool.args"] = json.dumps(_block(tool, "input") or {}, sort_keys=True)
            if resp.stop_reason == "refusal":
                details = getattr(resp, "stop_details", None)
                attrs["refusal.category"] = str(getattr(details, "category", "") or "")
                span.set_status(Status(StatusCode.ERROR, "refusal"))
            span.set_attributes(attrs)
            return resp

    # ------------------------------------------------------------------ history helpers
    def _ingest(self, message, state: AgentState, record: bool) -> None:
        if isinstance(message, MultiToolMessage):
            blocks = [self._result_block(m, state, record) for m in message.tool_messages]
            self._append_user(state, blocks)
        elif isinstance(message, ToolMessage):
            if message.requestor == "assistant":
                self._append_user(state, [self._result_block(message, state, record)])
        elif isinstance(message, UserMessage):
            if message.content:
                self._append_user(state, [{"type": "text", "text": message.content}])
        elif isinstance(message, AssistantMessage):            # replayed history only
            content = []
            if message.content:
                content.append({"type": "text", "text": message.content})
            for tc in message.tool_calls or []:
                content.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})
            if content:
                state.messages.append({"role": "assistant", "content": content})

    def _result_block(self, m: ToolMessage, state: AgentState, record: bool) -> dict:
        if record:
            name, t0 = state.pending.pop(m.id, ("?", None))
            with tracer().start_as_current_span("tool.observe", attributes={
                    "tool.name": name, "tool.kind": self.kinds.get(name, "?"), "tool.error": bool(m.error),
                    "tool.roundtrip_ms": round((time.perf_counter() - t0) * 1000, 1) if t0 else -1,
                    **({"tool.result": clip(m.content or "", 1500)} if self.cfg.trace_content else {})}) as s:
                if m.error:
                    s.set_status(Status(StatusCode.ERROR, "tool error"))
        return {"type": "tool_result", "tool_use_id": m.id, "content": m.content or "", "is_error": bool(m.error)}

    def _append_user(self, state: AgentState, blocks: List[dict]) -> None:
        last = state.messages[-1] if state.messages else None
        if last is not None and last["role"] == "user" and isinstance(last["content"], list):
            last["content"].extend(blocks)     # keep strict user/assistant alternation
        else:
            state.messages.append({"role": "user", "content": list(blocks)})

    def _tool_error(self, state: AgentState, tool_use_id: str, text: str) -> None:
        self._append_user(state, [{"type": "tool_result", "tool_use_id": tool_use_id, "content": text,
                                   "is_error": True}])

    def _say(self, state: AgentState, text: str) -> AssistantMessage:
        state.messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        return AssistantMessage(role="assistant", content=text)


def create_governed_agent(tools, domain_policy, **kwargs):
    """tau2 factory: `tau2 run --agent governed_react --agent-llm claude-opus-5-5 ...`"""
    return GovernedReActAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"),
                              llm_args=kwargs.get("llm_args"), task=kwargs.get("task"))
