"""Arbiter: a fixed, deterministic decision table per code. No LLM here on purpose - the Arbiter is what
an auditor reads to understand why a code was accepted, so it must be the same every time.

Inputs per code: Guideline Engine flags, Critic verdict, source (cascade / navigator / rule), repair round.
Outputs: accept | review | reject | repair(navigator | extractor | companion), a confidence, and a reason.

Confidence. When the model backend returns token probabilities (local Ollama does), a navigated code's
confidence is the model's probability of the path it chose (product over each choice, renormalised over the
allowed options - see confidence.py), times the Critic's probability of "supported" when the Critic checked it.
A code whose model confidence is below MIN_CONF is never auto-accepted: it goes to review. Without token
probabilities (scripted tests) it falls back to fixed per-source scores. Raw model probabilities are
overconfident until calibrated: evals/calibration.py reports the reliability table that justifies MIN_CONF.
"""
from __future__ import annotations

import os
from typing import Dict, List

from .schema import Candidate, Finding

BASE = {"rule": 0.95, "cascade": 0.9, "navigator": 0.85}
MAX_ROUNDS = 2
MIN_CONF = float(os.getenv("CCODER_MIN_CONF", "0.9"))   # auto-accept floor for model-confidence-scored codes


def model_confidence(c: Candidate):
    """Model probability that this code is right, or None when the backend gave no token probabilities."""
    if c.llm_conf is None:
        return None
    p = c.llm_conf
    crit = c.critic or {}
    if crit.get("code") == c.code and crit.get("verdict") == "supported" and crit.get("p") is not None:
        p *= crit["p"]
    return round(p, 4)


def decide(c: Candidate, f: Finding, rnd: int) -> Candidate:
    can_repair = rnd < MAX_ROUNDS
    flags, crit = c.flags, c.critic or {}
    mp = model_confidence(c)
    conf = mp if mp is not None else (BASE.get(c.source, 0.8) if c.source != "cascade" else max(c.confidence, 0.5))
    if any("fallback" in p for p in c.path):
        conf -= 0.2

    def out(status, why, target="", conf_=conf):
        c.status, c.repair_target, c.confidence = status, target, round(max(0.0, min(1.0, conf_)), 2)
        c.reasons.append(f"arbiter[{rnd}]: {status}{'(' + target + ')' if target else ''} - {why}")
        return c

    if not c.code:
        return out("repair", "no code found; re-read the evidence", "extractor") if can_repair and rnd == 0 \
            else out("review", "no code could be assigned to this finding", conf_=0.0)
    if "invalid" in flags:
        return out("repair", "code is not billable in FY2027", "navigator") if can_repair \
            else out("review", "still not a billable code after repair", conf_=0.2)
    missing = [x for x in flags if x.startswith("missing_companion")]
    if missing and can_repair:
        return out("repair", f"required companion code missing ({missing[0].split(':')[1]})", "companion")

    excl = [x for x in flags if x.startswith("excludes1:")]
    if excl:
        if crit.get("unclear") or "keep" not in crit:
            return out("review", f"Excludes1 conflict with {excl[0].split(':')[1]} not resolved", conf_=conf - 0.3)
        if not crit["keep"]:
            return out("reject", f"Excludes1 conflict with {crit.get('excludes1_with')}: critic kept the other code "
                                 f"({crit.get('rationale', '')}) [I.A.12.a]")
    verdict = crit.get("verdict")
    if verdict == "integral_symptom":
        return out("reject", f"symptom is integral to a coded diagnosis ({crit.get('rationale', '')}) [I.B.5]")
    if verdict == "more_specific_documented":
        return out("repair", f"critic found more detail: {crit.get('detail_found', '')}", "navigator") if can_repair \
            else out("review", "more specific detail documented but not resolved", conf_=conf - 0.3)
    if verdict == "unsupported":
        if f is not None and f.llm_assertion and f.llm_assertion != f.assertion and can_repair:
            return out("repair", "critic: unsupported, and the finding's assertion was contested", "extractor")
        return out("repair", f"critic: unsupported ({crit.get('rationale', '')})", "navigator") if can_repair \
            else out("review", "critic still finds the code unsupported", conf_=conf - 0.4)
    if missing or any(x == "missing_etiology" for x in flags):
        return out("review", "a required companion/etiology code is still missing", conf_=conf - 0.3)
    if mp is not None and mp < MIN_CONF and (c.settled == "accept" or verdict == "supported"):
        return out("review", f"model confidence {mp:.2f} below the auto-accept floor {MIN_CONF}")
    if c.settled == "accept":
        return out("accept", "all guideline checks passed")
    if verdict == "supported":
        return out("accept", f"critic: supported ({crit.get('rationale', '')})", conf_=conf if mp is not None else conf - 0.1)
    if excl and crit.get("keep"):
        return out("accept", "kept over its Excludes1 conflict by the critic", conf_=conf if mp is not None else conf - 0.1)
    return out("review", f"unsettled ({', '.join(flags)}) and no decisive critic verdict", conf_=conf - 0.3)


def decide_all(cands: List[Candidate], findings: Dict[str, Finding], rnd: int) -> List[Candidate]:
    for c in cands:
        if c.status == "reject" and rnd > 0:
            continue
        decide(c, findings.get(c.fid), rnd)
    return cands
