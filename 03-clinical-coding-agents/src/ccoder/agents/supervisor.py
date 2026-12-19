"""Supervisor: applies the setting-aware assertion policy, then the cascade gate, then fans out.

Assertion policy (ICD-10-CM Official Guidelines FY2027):
  negated    -> dismiss.
  uncertain  -> inpatient: code as if established (Section II.H principal / III.C additional diagnoses).
                outpatient: do not code; code signs/symptoms instead (Section IV.H). The symptom must be
                its own finding; the Coverage check flags the chart if none was coded.
  history    -> code the personal-history Z code instead of the disease (Z85-Z87 family of codes).
  family     -> code the family-history Z code (Z80-Z84).
  present    -> code it.

Cascade gate: a finding skips hierarchy navigation only if the prior is confident about a billable code
*and* that code is lexically grounded in this finding (its description/index term shares the finding's key
words). Confidence without grounding is not enough; grounding without confidence goes to the Navigator.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ..icd import ICD10CM, stem, tokens
from ..schema import Candidate, Finding, Note, PriorCode

POLICY = {
    "negated": ("dismiss", "negated in the note: not coded"),
    "family": ("code", "family history: code Z80-Z84, not the disease (I.C.21.c.4)"),
    "history": ("code", "personal history: code the history Z code, not the active disease (I.C.21.c.4)"),
}


def apply_policy(f: Finding, setting: str) -> Finding:
    if f.assertion in POLICY:
        f.action, f.reason = POLICY[f.assertion]
    elif f.assertion == "uncertain":
        if setting == "inpatient":
            f.action, f.reason = "code", "uncertain diagnosis at discharge, inpatient: code as if established (II.H / III.C)"
        else:
            f.action, f.reason = "dismiss", "uncertain diagnosis, outpatient: do not code; code symptoms instead (IV.H)"
    else:
        f.action, f.reason = "code", "documented as present"
    prefix = {"history": "personal history of ", "family": "family history of "}.get(f.assertion, "")
    f.query = prefix + f.condition
    return f


def grounding_overlap(icd: ICD10CM, code: str, text: str) -> float:
    """Share of the finding's key words found in the code's description, inclusion terms or index entries."""
    want = {stem(t) for t in tokens(text)}
    if not want:
        return 0.0
    have = icd.terms(code)
    return len(want & have) / len(want)


class Supervisor:
    def __init__(self, icd: ICD10CM, cascade_threshold: float = 0.9, min_overlap: float = 0.6):
        self.icd, self.tau, self.min_overlap = icd, cascade_threshold, min_overlap

    def route(self, note: Note, findings: List[Finding], prior: List[PriorCode]) -> Tuple[List[Candidate], List[Finding], List[Finding]]:
        """Returns (cascade candidates, findings for the Navigator, dismissed findings)."""
        cascade, navigate, dismissed = [], [], []
        confident = [p for p in prior if p.prob >= self.tau and self.icd.is_billable(p.code)[0]]
        for f in findings:
            apply_policy(f, note.setting)
            if f.action == "dismiss":
                dismissed.append(f)
                continue
            hit = None
            if f.assertion in ("present", "uncertain"):
                # score against both the verbatim quote and the model's paraphrase (seen live: the model wrote
                # "antico: apixaban"), keeping the better of the two
                g_of = lambda code: max(grounding_overlap(self.icd, code, f.condition),
                                        grounding_overlap(self.icd, code, f.quote))
                scored = sorted(((g_of(p.code), p) for p in confident), key=lambda x: -x[0])
                if scored and scored[0][0] >= self.min_overlap:
                    g, hit = scored[0]
                    # second opinion from the index: if a code found for this very finding is better grounded
                    # than the prior's pick, the prior is confident about the wrong code -> navigate instead
                    rivals = {c for q in (f.condition, f.quote) for c, _, _ in self.icd.search(q, k=5)
                              if self.icd.is_billable(c)[0]}
                    if any(g_of(c) > g for c in rivals if c != hit.code):
                        hit = None
            if hit:
                cascade.append(Candidate(hit.code, f.fid, ["cascade"], "cascade", confidence=hit.prob,
                                         reasons=[f"prior p={hit.prob} and grounded in '{f.quote}'"]))
            else:
                navigate.append(f)
        return cascade, navigate, dismissed

    @staticmethod
    def by_id(findings: List[Finding]) -> Dict[str, Finding]:
        return {f.fid: f for f in findings}
