"""Evidence Critic: an LLM second look, only at codes the Guideline Engine could not settle.

Each question is narrow and comes with the evidence, so even a small local model can answer it:
  specificity        "the code is 'unspecified' - does the note state the detail (stage, type, side...)?"
  weak_grounding     "does this evidence actually support this code?"
  excludes1:<code>   "these two cannot be reported together - which one does the documentation support?"
Codes the rules settled are never sent here: that keeps cost down and keeps judgement where rules run out.
"""
from __future__ import annotations

from typing import Dict, List

from ..icd import ICD10CM
from ..schema import Candidate, Finding, Note
from .navigator import context

SYSTEM = """You are a coding auditor checking one ICD-10-CM code against the clinical documentation.
Judge only from the note excerpt. Be strict: if the note does not clearly support the code, say so."""

SCHEMA = {"type": "object", "required": ["verdict", "rationale"], "properties": {
    "verdict": {"type": "string", "enum": ["supported", "unsupported", "more_specific_documented", "integral_symptom"]},
    "detail_found": {"type": "string"},
    "rationale": {"type": "string"}}}

PAIR = {"type": "object", "required": ["keep", "rationale"], "properties": {
    "keep": {"type": "string", "enum": ["first", "second", "unclear"]}, "rationale": {"type": "string"}}}


class EvidenceCritic:
    def __init__(self, icd: ICD10CM, llm):
        self.icd, self.llm = icd, llm

    def review(self, note: Note, cands: List[Candidate], findings: Dict[str, Finding]) -> None:
        by_code = {c.code: c for c in cands}
        done_pairs = set()
        for c in cands:
            if not c.code or c.settled != "unsettled" or (c.critic or {}).get("code") == c.code:
                continue   # settled by rules, or already reviewed in an earlier round with the same code
            f = findings.get(c.fid)
            excerpt = context(note, f) if f else note.text[:1200]
            excl = [x.split(":", 1)[1] for x in c.flags if x.startswith("excludes1:")]
            for other in excl:
                pair = tuple(sorted((c.code, other)))
                if pair in done_pairs or other not in by_code:
                    continue
                done_pairs.add(pair)
                o = by_code[other]
                fo = findings.get(o.fid)
                user = (f"Two codes have an Excludes1 conflict and cannot both be reported.\n"
                        f"first: {c.code} {self.icd.desc(c.code)} (evidence: \"{f.quote if f else ''}\")\n"
                        f"second: {o.code} {self.icd.desc(o.code)} (evidence: \"{fo.quote if fo else ''}\")\n"
                        f"Note excerpt: ...{excerpt}...\nWhich one does the documentation support?")
                out = self.llm.json("critic", SYSTEM, user, PAIR) or {"keep": "unclear", "rationale": "no answer"}
                kp = out.get("_conf", {}).get("keep", {}).get("p")
                for x, keep in ((c, "first"), (o, "second")):
                    x.critic = {**(x.critic or {}), "code": x.code, "excludes1_with": (o if x is c else c).code,
                                "keep": out["keep"] == keep, "unclear": out["keep"] == "unclear",
                                "rationale": out.get("rationale", ""), "p": kp}
            other_flags = [x for x in c.flags if not x.startswith(("excludes1:", "invalid", "missing_"))]
            if not other_flags:
                continue
            ask = []
            if "specificity" in other_flags:
                ask.append("This is an 'unspecified' code. If the note documents a more specific detail "
                           "(stage, type, acuity, side, organism), answer more_specific_documented and quote the detail.")
            if "symptom_with_dx" in other_flags:
                dx = [o.code + " " + self.icd.desc(o.code) for o in cands if o.code[:1] not in "RZ" and o.code][:6]
                ask.append("This is a symptom code. Other diagnoses on the chart: " + "; ".join(dx) + ". If the symptom is "
                           "routinely part of one of them, answer integral_symptom; if it is separate, answer supported.")
            if "verify" in other_flags:
                ask.append("Does the evidence document this condition in this patient? Answer unsupported if the "
                           "evidence is a test, procedure, order or medication, or describes a different condition.")
            if "weak_grounding" in other_flags:
                ask.append("Check carefully that the evidence really describes this condition.")
            user = (f"Code: {c.code} {self.icd.desc(c.code)}\nEvidence: \"{f.quote if f else ''}\"\n"
                    f"Note excerpt: ...{excerpt}...\n" + "\n".join(ask))
            out = self.llm.json("critic", SYSTEM, user, SCHEMA) or {"verdict": "unclear", "rationale": "no answer"}
            vc = out.pop("_conf", {}).get("verdict", {})
            c.critic = {**(c.critic or {}), **out, "code": c.code, "p": vc.get("p"), "margin": vc.get("margin")}
