"""Guideline Engine: deterministic combine + check over the whole code set, each rule tied to a citation in the
ICD-10-CM Official Guidelines for Coding and Reporting FY2027 or to a note in the FY2027 tabular list.

For every candidate it decides one of:
  settled = "accept"     valid, specific, grounded, no conflict           -> Critic is skipped
  settled = "reject"     breaks a hard rule that repair cannot fix here    -> Arbiter rejects with the citation
  settled = "unsettled"  rules cannot decide (flags say why)               -> Evidence Critic looks at it
It also rewrites combinations (I10 + N18.4 -> I12.9 + N18.4) because the guideline *requires* the
combination code; that is not a judgement call, so it is not left to a model.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .agents.supervisor import grounding_overlap
from .icd import ICD10CM, parse_refs, stem, tokens
from .schema import Candidate, Finding, Note

CIT = {
    "valid": "I.B.2 Level of detail / I.A.5 7th characters",
    "with": "I.A.15 'With' convention",
    "dm": "I.C.4.a Diabetes mellitus",
    "htn_heart": "I.C.9.a.1 Hypertension with heart disease",
    "htn_ckd": "I.C.9.a.2 Hypertensive chronic kidney disease",
    "htn_heart_ckd": "I.C.9.a.3 Hypertensive heart and chronic kidney disease",
    "excl1": "I.A.12.a Excludes1",
    "manif": "I.A.13 Etiology/manifestation convention",
    "addl": "Tabular 'Use additional code' note",
    "spec": "I.A.9.b 'Unspecified' codes / I.B.2 Level of detail",
    "symptom": "I.B.5 Conditions that are an integral part of a disease process",
}
# words in 'use additional code' notes that say nothing about the clinical concept itself
NOTE_FILLER = {"code", "codes", "identify", "use", "additional", "applicable", "any", "associated", "known", "using",
               "if", "such", "condition", "conditions", "disease", "diseases", "status", "underlying", "type", "specific"}
UNRELATED = re.compile(r"\b(not related|unrelated|not due to|not secondary to)\b", re.I)


def _cat(code: str) -> str:
    return code.replace(".", "")[:3]


def _has(cands: List[Candidate], prefixes: Tuple[str, ...]) -> List[Candidate]:
    return [c for c in cands if c.settled != "reject" and c.code.replace(".", "").startswith(prefixes)]


class GuidelineEngine:
    def __init__(self, icd: ICD10CM, min_grounding: float = 0.34):
        self.icd, self.min_grounding = icd, min_grounding

    def run(self, note: Note, cands: List[Candidate], findings: Dict[str, Finding]) -> List[Candidate]:
        empty = [c for c in cands if not c.code]      # Navigator found nothing: the Arbiter routes these to repair
        for c in empty:
            c.settled, c.flags = "unsettled", ["no_code"]
        cands = self._dedupe([c for c in cands if c.code])
        for c in cands:   # re-runs (after repair / rejections) start clean but keep the rewrite history
            c.settled, c.flags = "", []
            c.rules = [r for r in c.rules if r.startswith("R-COMBO")]
        self._validity(cands)
        cands = self._combinations(note, cands, findings)
        self._companions(cands)
        self._documented_additional(note, cands)
        self._excludes1(cands)
        self._manifestation(cands)
        self._specificity_and_grounding(cands, findings)
        self._symptoms(cands)
        self._verify_navigated(cands)
        for c in cands:
            if not c.settled:
                c.settled = "unsettled" if c.flags else "accept"
        return cands + empty

    # ------------------------------------------------------------------ rules
    def _dedupe(self, cands: List[Candidate]) -> List[Candidate]:
        out: Dict[str, Candidate] = {}
        for c in cands:
            if c.code in out:
                out[c.code].reasons.append(f"also supported by finding {c.fid}")
            else:
                out[c.code] = c
        return list(out.values())

    def _validity(self, cands):
        for c in cands:
            ok, why = self.icd.is_billable(c.code)
            if not ok:
                c.flags.append("invalid")
                c.rules.append(f"R-VALID: {why} [{CIT['valid']}]")

    def _combinations(self, note, cands, findings) -> List[Candidate]:
        def unrelated(c: Candidate) -> bool:
            f = findings.get(c.fid)
            return bool(f and UNRELATED.search(note.text[max(0, f.start - 120): f.start + len(f.quote) + 120]))

        ckd = _has(cands, ("N18",))
        hf = _has(cands, ("I50",))
        stage_5 = any(c.code.startswith(("N18.5", "N18.6")) for c in ckd)
        # Diabetes + CKD -> diabetic CKD ("with" presumes the link unless the provider says otherwise)
        for dm in _has(cands, ("E109", "E119", "E139")):
            if ckd and not unrelated(dm):
                new = dm.code[:3] + ".22"
                self._replace(dm, new, f"R-COMBO-DM: diabetes + {ckd[0].code} -> {new} [{CIT['with']}; {CIT['dm']}]")
        for dm in _has(cands, ("E10", "E11", "E13")):   # other diabetic complications coded: add .22 alongside
            if ckd and not unrelated(dm) and not _has(cands, (dm.code[:3] + "22",)):
                new = dm.code[:3] + ".22"
                cands.append(Candidate(new, dm.fid, [f"rule: {new}"], "rule",
                                       rules=[f"R-COMBO-DM: {dm.code} + {ckd[0].code} -> add {new} [{CIT['with']}; {CIT['dm']}]"],
                                       reasons=[f"added because diabetes ({dm.code}) and CKD are both documented"]))
        # Hypertension + heart failure and/or CKD -> I11 / I12 / I13
        for h in _has(cands, ("I10",)):
            if unrelated(h):
                h.rules.append("R-COMBO-HTN skipped: provider documents the conditions as unrelated")
                continue
            if hf and ckd:
                new, cit = ("I13.2" if stage_5 else "I13.0"), CIT["htn_heart_ckd"]
            elif ckd:
                new, cit = ("I12.0" if stage_5 else "I12.9"), CIT["htn_ckd"]
            elif hf:
                new, cit = "I11.0", CIT["htn_heart"]
            else:
                continue
            self._replace(h, new, f"R-COMBO-HTN: hypertension + {'HF ' if hf else ''}{'CKD' if ckd else ''} -> {new} [{cit}]")
        return self._dedupe(cands)

    def _replace(self, c: Candidate, new: str, rule: str):
        c.rules.append(rule)
        c.reasons.append(f"rewritten from {c.code}")
        c.code, c.source, c.path = new, "rule", c.path + [f"rule: {new}"]

    def _companions(self, cands):
        need = {("E10.22", "E11.22", "E13.22", "I12", "I13"): ("N18", "stage of chronic kidney disease"),
                ("I11.0", "I13.0", "I13.2"): ("I50", "type of heart failure")}
        for c in cands:
            for owners, (pref, what) in need.items():
                if c.code.startswith(owners) and not _has(cands, (pref.replace(".", ""),)):
                    c.flags.append(f"missing_companion:{pref}")
                    c.rules.append(f"R-ADDL: {c.code} requires an additional code for the {what} ({pref}) [{CIT['addl']}]")

    def _documented_additional(self, note: Note, cands):
        """Generic, data-driven R-ADDL over all 'use additional code' (793) and 'code also' (326) notes.

        Most of these notes are 'if applicable' lists of alternatives (I25.10 lists five tobacco codes), so
        enforcing them as mandatory fired 1,470 times on 2,313 human-coded MIMIC demo codes. The rule only fires
        when the concept the note names is written in this chart and nothing on the chart codes it."""
        if not note.text:
            return
        words = {stem(t) for t in tokens(note.text)}
        codes = [c.code for c in cands if "invalid" not in c.flags]
        raised = {x.split(":")[1] for c in cands for x in c.flags if x.startswith("missing_companion")}
        for c in cands:
            if "invalid" in c.flags:
                continue
            for kind in ("useAdditionalCode", "codeAlso"):
                for n in self.icd.notes(c.code, kind):
                    refs = parse_refs(n)
                    if not refs or any(r.covers(o) for o in codes if o != c.code for r in refs):
                        continue
                    concept = re.sub(r"\([^)]*\)", " ", n)
                    want = {stem(t) for t in tokens(concept) if t not in NOTE_FILLER and not t[:1].isdigit()}
                    if not want or not want <= words:
                        continue
                    cat = refs[0].lo.replace(".", "")[:3]
                    if cat in raised:
                        continue
                    raised.add(cat)
                    what = " ".join(t for t in tokens(concept) if t not in NOTE_FILLER)
                    c.flags.append(f"missing_companion:{cat}:{what}")
                    c.rules.append(f"R-ADDL-DOC: '{n}' is documented in the note but not coded "
                                   f"[{CIT['addl'] if kind == 'useAdditionalCode' else 'Tabular code also note'}]")

    def _excludes1(self, cands):
        live = [c for c in cands if "invalid" not in c.flags]
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                note = self.icd.excludes1_conflict(a.code, b.code) or self.icd.excludes1_conflict(b.code, a.code)
                if note:
                    for x, y in ((a, b), (b, a)):
                        x.flags.append(f"excludes1:{y.code}")
                        x.rules.append(f"R-EXCL1: {a.code} and {b.code} cannot be reported together: '{note}' [{CIT['excl1']}]")

    def _manifestation(self, cands):
        for c in cands:   # manifestation codes, or codes whose own entry says 'code first' (e.g. D63.1 -> N18)
            manif = "in diseases classified elsewhere" in self.icd.desc(c.code).lower()
            notes = self.icd.notes(c.code, "codeFirst", inherited=manif)
            refs = [r for n in notes for r in parse_refs(n)]
            if refs and not any(r.covers(o.code) for o in cands if o is not c for r in refs):
                c.flags.append("missing_etiology")
                c.rules.append(f"R-MANIF: {c.code} is a manifestation code; the underlying condition must be coded first [{CIT['manif']}]")

    def _specificity_and_grounding(self, cands, findings):
        for c in cands:
            if "invalid" in c.flags:
                continue
            d = self.icd.desc(c.code).lower()
            if c.source != "rule" and "unspecified" in d and "or unspecified" not in d:
                c.flags.append("specificity")
                c.rules.append(f"R-SPEC: unspecified code; check the record for more detail [{CIT['spec']}]")
            f = findings.get(c.fid)
            if f is not None and c.source != "rule":
                g = grounding_overlap(self.icd, c.code, f.condition)
                if g < self.min_grounding and not f.assertion in ("history", "family"):
                    c.flags.append("weak_grounding")
                    c.rules.append(f"R-GROUND: code description shares little with '{f.condition}' ({g:.2f})")

    def _symptoms(self, cands):
        dx = [c.code for c in cands if c.code[:1] not in "RZ" and "invalid" not in c.flags]
        for c in cands:
            if c.code.startswith("R") and dx and not c.code.startswith("R65"):   # R65.2x severe sepsis is not a symptom
                c.flags.append("symptom_with_dx")
                c.rules.append(f"R-SYMPTOM: symptom code alongside definitive diagnoses {dx[:4]}; "
                               f"report only if not routinely part of them [{CIT['symptom']}]")

    def _verify_navigated(self, cands):
        """Auto-finalize gate: a code the LLM navigated to is never accepted on word overlap alone (seen live:
        "venous duplex ordered" -> Q43.4 duplication of intestine passed the lexical check). The Critic must
        confirm the evidence documents the condition before the chart may skip a human."""
        for c in cands:
            if c.source == "navigator" and "invalid" not in c.flags and not c.flags:
                c.flags.append("verify")
