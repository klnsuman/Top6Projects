"""Human-in-the-loop sign-off gate for state-changing (WRITE) tool calls.

    model proposes write  ->  policy checks (deterministic)  ->  approver (auto / human / ...)  ->  execute
                                     | any "block" fails              | denies
                                     v                                v
                       tool_result(is_error) back to the model: "NOT EXECUTED: <why> / <what to do>"

READ tools never pass through here; only the calls that change the world do. Every decision is written
to an append-only audit log with the evidence the decision was based on.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from .rules import HIGH_RISK, RULES, Check, check_confirmation
from .trajectory import Event, build_evidence


@dataclass
class ActionRequest:
    domain: str
    tool: str
    args: dict
    task_id: str = ""
    risk: str = "medium"                 # medium | high
    checks: List[Check] = field(default_factory=list)

    def summary(self) -> str:
        return f"{self.tool}({json.dumps(self.args, sort_keys=True)})"


@dataclass
class Decision:
    allowed: bool
    stage: str                           # policy | approver | shadow | off
    approver: str
    reasons: List[str]
    checks: List[Check]
    risk: str
    latency_ms: float = 0.0
    would_block: bool = False            # shadow mode: what enforce would have done

    def feedback_for_model(self) -> str:
        """What the model reads when its call is not executed. Written to be acted on, not just logged."""
        lines = ["ACTION NOT EXECUTED: blocked by the governance gate before it reached the system."]
        failed = [c for c in self.checks if not c.ok and c.severity == "block"]
        for c in failed:
            lines.append(f"- [{c.rule_id}] {c.message}")
        if self.stage == "approver":
            lines.append(f"- [{self.approver.upper()}] " + "; ".join(self.reasons))
        lines.append("Follow the policy: gather the missing facts or confirmation, or explain to the user why "
                     "this cannot be done. Do not retry the same call unchanged.")
        return "\n".join(lines)


# ----------------------------------------------------------------------------------------- approvers
class Approver:
    name = "base"

    def review(self, req: ActionRequest) -> tuple:
        raise NotImplementedError


class AutoApprover(Approver):
    """Approves anything that passed every policy check. Used for unattended benchmark runs."""
    name = "auto"

    def review(self, req):
        return True, "all policy checks passed"


class DenyAllApprover(Approver):
    """Read-only mode: nothing that changes state is executed."""
    name = "deny_all"

    def review(self, req):
        return False, "read-only mode: state-changing actions are disabled"


class HumanApprover(Approver):
    """Blocks until a person signs off. `ask` is injectable (terminal prompt, Slack button, web UI...)."""
    name = "human"

    def __init__(self, ask: Optional[Callable[[ActionRequest], tuple]] = None):
        self.ask = ask or terminal_prompt

    def review(self, req):
        return self.ask(req)


class RiskBasedApprover(Approver):
    """Auto-approve routine writes; send high-risk or large-amount ones to a human."""
    name = "human_on_risk"

    def __init__(self, human: HumanApprover):
        self.human, self.auto = human, AutoApprover()

    def review(self, req):
        return (self.human if req.risk == "high" else self.auto).review(req)


def terminal_prompt(req: ActionRequest) -> tuple:
    print("\n" + "=" * 70 + "\n  SIGN-OFF REQUIRED  (" + req.risk + " risk)\n  " + req.summary())
    for c in req.checks:
        mark = "PASS" if c.ok else ("WARN" if c.severity == "warn" else "FAIL")
        print(f"   {mark:4}  [{c.rule_id}] {c.message}")
    ans = input("  Approve? [y/N] (optional note after a space): ").strip()
    ok = ans.lower().startswith("y")
    return ok, ans[1:].strip() or ("approved by supervisor" if ok else "rejected by supervisor")


def make_approver(name: str, ask=None) -> Approver:
    human = HumanApprover(ask)
    return {"auto": AutoApprover(), "deny_all": DenyAllApprover(), "human": human,
            "human_on_risk": RiskBasedApprover(human)}[name]


# ----------------------------------------------------------------------------------------- audit log
class AuditLog:
    _lock = threading.Lock()

    def __init__(self, path: Optional[Path]):
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, req: ActionRequest, dec: Decision, trace_id: str = "") -> None:
        if not self.path:
            return
        rec = {"ts": time.time(), "trace_id": trace_id, "task_id": req.task_id, "domain": req.domain,
               "tool": req.tool, "args": req.args,
               "args_sha256": hashlib.sha256(json.dumps(req.args, sort_keys=True).encode()).hexdigest()[:16],
               "risk": dec.risk, "allowed": dec.allowed, "would_block": dec.would_block, "stage": dec.stage,
               "approver": dec.approver, "reasons": dec.reasons, "checks": [asdict(c) for c in dec.checks]}
        with self._lock, open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


# ----------------------------------------------------------------------------------------- the gate
class Gate:
    def __init__(self, domain: str, write_tools: set, mode: str = "enforce", approver: Optional[Approver] = None,
                 policy_now=None, risk_amount_threshold: float = 500.0, audit: Optional[AuditLog] = None):
        self.domain, self.write_tools, self.mode = domain, write_tools, mode
        self.approver = approver or AutoApprover()
        self.policy_now, self.threshold = policy_now, risk_amount_threshold
        self.audit = audit or AuditLog(None)

    def _risk(self, tool: str, args: dict) -> str:
        amounts = [v for k, v in args.items() if k in ("amount", "total_due") and isinstance(v, (int, float))]
        return "high" if tool in HIGH_RISK or any(a >= self.threshold for a in amounts) else "medium"

    def review(self, tool: str, args: dict, events: List[Event], task_id: str = "", trace_id: str = "") -> Decision:
        t0 = time.perf_counter()
        req = ActionRequest(self.domain, tool, args, task_id, self._risk(tool, args))
        if self.mode == "off":
            dec = Decision(True, "off", "none", ["gate disabled"], [], req.risk)
            return self._finish(req, dec, t0, trace_id)

        ev = build_evidence(events, self.write_tools)
        checks: List[Check] = []
        conf = check_confirmation(self.domain, tool, args, events, self.write_tools)
        if conf:
            checks.append(conf)
        rule = RULES.get(self.domain, {}).get(tool)
        if rule:
            checks += rule(args, ev, self.policy_now)
        req.checks = checks
        blocking = [c for c in checks if not c.ok and c.severity == "block"]

        if self.mode == "shadow":
            dec = Decision(True, "shadow", "none", [c.message for c in blocking] or ["would allow"], checks,
                           req.risk, would_block=bool(blocking))
        elif blocking:
            dec = Decision(False, "policy", "rules", [c.rule_id for c in blocking], checks, req.risk, would_block=True)
        else:
            ok, note = self.approver.review(req)
            dec = Decision(ok, "approver", self.approver.name, [note], checks, req.risk, would_block=not ok)
        return self._finish(req, dec, t0, trace_id)

    def _finish(self, req, dec, t0, trace_id):
        dec.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.audit.write(req, dec, trace_id)
        return dec
