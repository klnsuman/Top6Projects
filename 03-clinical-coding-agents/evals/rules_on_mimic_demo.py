"""Guideline Engine on real, human-coded MIMIC-IV admissions (public demo, 100 patients, codes only - no notes).

Question: how often do the deterministic rules fire on code sets that professional coders already finalised?
A rule that fires a lot on accepted human coding is either catching real issues or is too strict - both are
worth knowing before it gates an LLM. Also measures how many historic codes are no longer valid in FY2027
(MIMIC spans 2008-2019; the code set changes every October).

  python -m evals.rules_on_mimic_demo           -> results/rules_on_mimic_demo.json (codes only, no PHI)
"""
import json
from collections import Counter
from pathlib import Path

from ccoder.icd import ICD10CM, parse_refs
from ccoder.mimic import load_codes
from ccoder.rules import GuidelineEngine
from ccoder.schema import Candidate, Note

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data/raw/mimic_demo/mimic-iv-clinical-database-demo-2.2/hosp/diagnoses_icd.csv.gz"


def main():
    icd = ICD10CM.load()
    eng = GuidelineEngine(icd)
    adm = load_codes(DEMO)
    fired, examples = Counter(), {}
    invalid, total, combos, clean = Counter(), 0, 0, 0
    note = Note("demo", "", "inpatient")
    for h, codes in adm.items():
        total += len(codes)
        cands = eng.run(note, [Candidate(c, "", source="human") for c in codes], {})
        out = {c.code for c in cands}
        if out != set(codes):
            combos += 1
        flags = set()
        for c in cands:
            for f in c.flags:
                k = f.split(":")[0]
                flags.add(k)
                fired[k] += 1
                examples.setdefault(k, {"hadm": "demo", "code": c.code, "rule": c.rules[-1] if c.rules else ""})
                if k == "invalid":
                    invalid[c.code] += 1
        hard = flags - {"specificity", "symptom_with_dx"}   # soft: questions for the Critic, not errors
        clean += not hard
    # what a strict, mandatory reading of every 'use additional code' note would do to accepted human coding
    strict, strict_adm = 0, 0
    for codes in adm.values():
        hit = 0
        for c in codes:
            if not icd.is_billable(c)[0]:
                continue
            for n in icd.notes(c, "useAdditionalCode"):
                refs = parse_refs(n)
                if refs and not any(r.covers(o) for o in codes if o != c for r in refs):
                    hit += 1
        strict += hit
        strict_adm += hit > 0
    res = {
        "admissions": len(adm), "codes": total,
        "codes_invalid_in_fy2027": sum(invalid.values()),
        "invalid_rate": round(sum(invalid.values()) / total, 4),
        "top_invalid": invalid.most_common(10),
        "admissions_where_combination_rules_rewrote_codes": combos,
        "admissions_with_no_hard_flag": clean,
        "flag_counts": dict(fired),
        "strict_use_additional_code_unsatisfied": strict,
        "admissions_failing_strict_use_additional_code": strict_adm,
        "example_per_flag": examples,
    }
    out = ROOT / "results/rules_on_mimic_demo.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
