"""Deterministic parts: code set, guideline engine, arbiter, assertion cues, data-use guard."""
import json
from pathlib import Path

import pytest

from ccoder import arbiter
from ccoder.agents.extractor import cue_assertion, locate
from ccoder.icd import ICD10CM, Ref, parse_refs
from ccoder.llm import DataUseViolation, OllamaLLM
from ccoder.rules import GuidelineEngine
from ccoder.schema import Candidate, Finding, Note

icd = ICD10CM.load()
eng = GuidelineEngine(icd)
NOTE = Note("t", "Hypertension. Heart failure. CKD.", "inpatient")


def run(*codes):
    cands = [Candidate(c, "") for c in codes]
    return {c.code: c for c in eng.run(NOTE, cands, {})}


def test_gold_codes_are_billable_fy2027():
    for line in open(Path(__file__).parents[1] / "data/synthetic/notes.jsonl"):
        for c in json.loads(line)["gold"]:
            assert icd.is_billable(c)[0], c


@pytest.mark.parametrize("code,ok", [("E11.22", True), ("E11", False), ("N18.3", False), ("N18.31", True),
                                     ("S52.502A", True), ("S52.502", False), ("S52.502Z", False),
                                     ("W19.XXXA", True), ("W19A", False), ("Q99.99", False), ("E1122", True)])
def test_billability_and_seventh_character(code, ok):
    assert icd.is_billable(code)[0] is ok


def test_note_reference_ranges():
    assert Ref("N18.1", "N18.6").covers("N18.31") and not Ref("N18.1", "N18.4").covers("N18.6")
    assert any(r.covers("E13.9") for r in parse_refs("postpancreatectomy diabetes mellitus (E13.-)"))


@pytest.mark.parametrize("codes,expect", [
    (("I10", "N18.4"), "I12.9"), (("I10", "N18.6"), "I12.0"), (("I10", "I50.22"), "I11.0"),
    (("I10", "I50.22", "N18.4"), "I13.0"), (("I10", "I50.22", "N18.5"), "I13.2"), (("E11.9", "N18.2"), "E11.22")])
def test_combination_codes(codes, expect):
    out = run(*codes)
    assert expect in out and "I10" not in out and "E11.9" not in out
    assert out[expect].settled in ("accept", "unsettled")


def test_unrelated_documentation_blocks_the_combination():
    note = Note("t", "Hypertension. CKD stage 4, not related to the hypertension.", "inpatient")
    f = {"h": Finding("h", "Hypertension", 0, "hypertension", "present")}
    out = {c.code: c for c in eng.run(note, [Candidate("I10", "h"), Candidate("N18.4", "")], f)}
    assert "I10" in out and "I12.9" not in out


def test_additional_dm_complication_adds_e11_22():
    out = run("E11.65", "N18.2")
    assert {"E11.65", "E11.22", "N18.2"} <= set(out)


def test_missing_companion_and_manifestation_flags():
    assert "missing_companion:N18" in run("E11.22")["E11.22"].flags
    assert "missing_etiology" in run("D63.1")["D63.1"].flags
    assert "missing_etiology" not in run("D63.1", "N18.6")["D63.1"].flags


def test_excludes1_conflict_resolved_by_critic_then_arbiter():
    out = run("E11.9", "E13.9")
    assert any(f.startswith("excludes1:") for f in out["E13.9"].flags)
    out["E11.9"].critic = {"code": "E11.9", "keep": True, "unclear": False}
    out["E13.9"].critic = {"code": "E13.9", "keep": False, "unclear": False, "excludes1_with": "E11.9"}
    assert arbiter.decide(out["E13.9"], None, 0).status == "reject"
    assert any("I.A.12.a" in r for r in out["E13.9"].reasons)


def test_arbiter_repair_budget_then_review():
    c = Candidate("E11", "f1")
    eng.run(NOTE, [c], {})
    assert arbiter.decide(c, None, 0).status == "repair" and c.repair_target == "navigator"
    assert arbiter.decide(c, None, arbiter.MAX_ROUNDS).status == "review"


@pytest.mark.parametrize("text,quote,expect", [
    ("Chest x-ray showed no evidence of pneumonia.", "pneumonia", "negated"),
    ("Mother with breast cancer.", "breast cancer", "family"),
    ("History of colon cancer, resected.", "colon cancer", "history"),
    ("Treated for suspected community acquired pneumonia.", "community acquired pneumonia", "uncertain"),
    ("Admitted with acute kidney injury.", "acute kidney injury", None),
    ("History of Present Illness: 68 year old man with type 2 diabetes", "type 2 diabetes", None)])
def test_assertion_cues(text, quote, expect):
    assert cue_assertion(text, locate(text, quote), quote)[0] == expect


def test_locate_is_whitespace_and_case_insensitive():
    assert locate("Dx:\n  Type 2   diabetes", "type 2 diabetes") == 6


@pytest.mark.parametrize("kwargs", [{"model": "gpt-oss:120b-cloud"}, {"model": "deepseek-v3.1:671b-cloud"},
                                    {"host": "http://10.0.0.5:11434"}, {"host": "https://api.example.com"}])
def test_data_use_guard_refuses_off_machine_models(kwargs):
    with pytest.raises(DataUseViolation):
        OllamaLLM(**kwargs)


def test_cascade_gate_rejects_confident_but_wrong_prior():
    from ccoder.agents.supervisor import Supervisor
    from ccoder.schema import PriorCode
    note = Note("t", "Long term current use of anticoagulant (apixaban)", "inpatient")
    f = Finding("f1", note.text, 0, "Long term current use of antico: apixaban", "present")   # garbled paraphrase
    cascade, nav, _ = Supervisor(icd).route(note, [f], [PriorCode("Z79.620", 0.99, "")])
    assert cascade == [] and nav == [f]      # index says Z79.01 is better grounded -> navigate
    cascade, _, _ = Supervisor(icd).route(note, [f], [PriorCode("Z79.01", 0.99, "")])
    assert [c.code for c in cascade] == ["Z79.01"]


def test_documented_additional_code_fires_only_when_concept_is_in_the_note():
    with_insulin = Note("t", "Type 2 diabetes. Long term use of insulin.", "inpatient")
    without = Note("t", "Type 2 diabetes, diet controlled.", "inpatient")
    flagged = {c.code: c for c in eng.run(with_insulin, [Candidate("E11.9", "")], {})}["E11.9"]
    assert any(x.startswith("missing_companion:Z79") for x in flagged.flags)
    assert any("R-ADDL-DOC" in r for r in flagged.rules)
    quiet = {c.code: c for c in eng.run(without, [Candidate("E11.9", "")], {})}["E11.9"]
    assert not any(x.startswith("missing_companion") for x in quiet.flags)
    covered = {c.code: c for c in eng.run(with_insulin, [Candidate("E11.9", ""), Candidate("Z79.4", "")], {})}
    assert not any(x.startswith("missing_companion") for x in covered["E11.9"].flags)


def _lp(tok, p, alts=()):
    import math
    return {"token": tok, "logprob": math.log(p), "top_logprobs": [{"token": a, "logprob": math.log(q)} for a, q in alts]}


def test_option_probs_renormalises_over_allowed_options_only():
    from ccoder.confidence import option_probs
    # '{"code": "' then J,1,8,.,9," ; at the first value token the raw model preferred junk ('Okay') that the
    # schema blocked; at the 3rd token it hesitated between 8 (J18.9) and 5 (J15.7)
    toks = [_lp('{"code": "', 1.0), _lp("J", 0.5, [("Okay", 0.5), ("J", 0.5)]), _lp("1", 1.0),
            _lp("8", 0.6, [("8", 0.6), ("5", 0.3), ("7", 0.1)]), _lp(".", 1.0), _lp("9", 1.0), _lp('"}', 1.0)]
    pr = option_probs(toks, "code", ["J18.9", "J15.7", "J12.0", "NONE"])
    assert abs(sum(pr.values()) - 1) < 1e-9
    assert abs(pr["J18.9"] - 0.6 / 0.9) < 1e-6 and abs(pr["J15.7"] - 0.3 / 0.9) < 1e-6   # '7' not allowed, 'Okay' ignored
    assert pr["J12.0"] == 0 and pr["NONE"] == 0


def test_low_model_confidence_blocks_auto_accept():
    c = Candidate("I48.91", "f1", ["I48.91"], "navigator", llm_conf=0.6)
    eng.run(NOTE, [c], {})
    c.critic = {"code": "I48.91", "verdict": "supported", "p": 0.99}
    assert arbiter.decide(c, None, 0).status == "review"
    c2 = Candidate("I48.0", "f1", ["I48.0"], "navigator", llm_conf=0.97)
    eng.run(NOTE, [c2], {})
    c2.critic = {"code": "I48.0", "verdict": "supported", "p": 0.99}
    d = arbiter.decide(c2, None, 0)
    assert d.status == "accept" and abs(d.confidence - 0.96) < 0.01
