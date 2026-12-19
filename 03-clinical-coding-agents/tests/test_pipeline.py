"""End-to-end pipeline tests on the synthetic notes with a scripted model and the real FY2027 code set."""
import json
from pathlib import Path

import pytest

from ccoder.pipeline import CodingPipeline
from ccoder.schema import Note

from .fakes import scripted

NOTES = {json.loads(l)["note_id"]: json.loads(l) for l in open(Path(__file__).parents[1] / "data/synthetic/notes.jsonl")}


def note(nid):
    n = NOTES[nid]
    return Note(nid, n["text"], n["setting"])


def codes(res, status=None):
    return {c["code"] for c in res["codes"] if status is None or c["status"] == status}


def F(quote, condition, assertion="present"):
    return {"quote": quote, "condition": condition, "assertion": assertion}


def test_s01_combinations_and_auto_finalize():
    findings = [F("Community acquired pneumonia, right lower lobe", "community acquired pneumonia"),
                F("Type 2 diabetes mellitus with diabetic chronic kidney disease", "type 2 diabetes mellitus with diabetic chronic kidney disease"),
                F("Chronic kidney disease stage 3a", "chronic kidney disease stage 3a"),
                F("4. Hypertension", "hypertension"),
                F("Long term use of insulin", "long term use of insulin")]
    targets = {"community acquired pneumonia": "J18.9", "type 2 diabetes mellitus with diabetic chronic kidney disease": "E11.22",
               "chronic kidney disease stage 3a": "N18.31", "hypertension": "I10", "long term use of insulin": "Z79.4"}
    out = CodingPipeline(scripted(findings, targets)).run(note("s01"))["result"]
    assert codes(out) == set(NOTES["s01"]["gold"])           # I10 rewritten to I12.9 by the guideline engine
    i12 = next(c for c in out["codes"] if c["code"] == "I12.9")
    assert any("I.C.9.a.2" in r for r in i12["rules"]) and i12["source"] == "rule"
    assert out["route"] == "auto_finalize"
    assert out["codes"][-1]["code"] == "Z79.4"                # Z codes sequenced last


def test_s03_negation_cue_overrides_the_model():
    findings = [F("Chest pain", "chest pain"),
                F("myocardial infarction was ruled out", "myocardial infarction"),          # model says present
                F("no evidence of pneumonia", "pneumonia"),
                F("Gastroesophageal reflux disease", "gastroesophageal reflux disease")]
    targets = {"chest pain": "R07.9", "myocardial infarction": "I21.9", "pneumonia": "J18.9",
               "gastroesophageal reflux disease": "K21.9"}
    out = CodingPipeline(scripted(findings, targets)).run(note("s03"))["result"]
    assert codes(out) == {"R07.9", "K21.9"}
    assert {d["assertion"] for d in out["dismissed_findings"]} == {"negated"}


def test_uncertain_inpatient_coded_but_outpatient_not():
    inpatient = [F("Suspected community acquired pneumonia", "community acquired pneumonia", "uncertain"),
                 F("Chronic obstructive pulmonary disease", "chronic obstructive pulmonary disease")]
    out = CodingPipeline(scripted(inpatient, {"community acquired pneumonia": "J18.9",
                                              "chronic obstructive pulmonary disease": "J44.9"})).run(note("s04"))["result"]
    assert codes(out) == {"J18.9", "J44.9"}
    outpatient = [F("Possible migraine", "migraine", "uncertain"), F("Assessment: Headache", "headache")]
    out = CodingPipeline(scripted(outpatient, {"migraine": "G43.909", "headache": "R51.9"})).run(note("s05"))["result"]
    assert codes(out) == {"R51.9"}
    assert "IV.H" in out["dismissed_findings"][0]["reason"]


def test_history_and_family_go_to_z_codes():
    findings = [F("acute kidney injury after poor oral intake", "acute kidney injury"),
                F("History of colon cancer", "colon cancer", "history"),
                F("Mother with breast cancer", "breast cancer", "family")]
    targets = {"acute kidney injury": "N17.9", "personal history of colon cancer": "Z85.038",
               "family history of breast cancer": "Z80.3"}
    out = CodingPipeline(scripted(findings, targets)).run(note("s06"))["result"]
    assert {"N17.9", "Z85.038", "Z80.3"} <= codes(out)


def test_companion_repair_adds_ckd_stage():
    findings = [F("Type 2 diabetes mellitus with diabetic chronic kidney disease", "type 2 diabetes mellitus with diabetic chronic kidney disease")]
    targets = {"type 2 diabetes mellitus with diabetic chronic kidney disease": "E11.22",
               "chronic kidney disease stage": "N18.31"}
    res = CodingPipeline(scripted(findings, targets)).run(note("s01"))
    out, audit = res["result"], res["audit"]
    assert {"E11.22", "N18.31"} <= codes(out)
    assert any(e["event"] == "companion" and e["added"] == "N18.31" for e in audit.events)


def test_critic_more_specific_triggers_navigator_repair():
    findings = [F("Paroxysmal atrial fibrillation", "atrial fibrillation")]
    targets = {"atrial fibrillation": "I48.91", ("atrial fibrillation", "repair"): "I48.0"}
    llm = scripted(findings, targets, critic={"I48.91": {"verdict": "more_specific_documented",
                                                         "detail_found": "paroxysmal", "rationale": "type documented"}})
    out = CodingPipeline(llm).run(note("s02"))["result"]
    assert "I48.0" in codes(out) and "I48.91" not in codes(out)
    assert out["repairs"] >= 1


def test_unresolved_critic_doubt_goes_to_human_review():
    findings = [F("Hyperlipidemia", "hyperlipidemia")]
    llm = scripted(findings, {"hyperlipidemia": "E78.5"},
                   critic={"E78.5": {"verdict": "unsupported", "rationale": "scripted doubt"}})
    out = CodingPipeline(llm).run(note("s18"))["result"]
    assert out["route"] == "human_review"
    assert any(c["status"] == "review" for c in out["codes"])


def test_ungrounded_quote_is_dropped_and_audited():
    findings = [F("Essential hypertension, well controlled", "essential hypertension"),
                F("Severe sepsis with septic shock", "septic shock")]     # not in the note
    res = CodingPipeline(scripted(findings, {"essential hypertension": "I10", "septic shock": "R65.21"})).run(note("s18"))
    assert codes(res["result"]) == {"I10"}
    ext = next(e for e in res["audit"].events if e["agent"] == "extractor")
    assert ext["dropped"][0]["reason"].startswith("ungrounded")


def test_finding_without_code_is_a_coverage_gap():
    findings = [F("Hypothyroidism, on levothyroxine", "hypothyroidism")]
    out = CodingPipeline(scripted(findings, {})).run(note("s14"))["result"]     # navigator finds nothing
    assert out["route"] == "human_review"
    assert any(g["type"] == "finding_not_coded" for g in out["coverage_gaps"])


def test_integral_symptom_is_rejected_with_citation():
    findings = [F("Community acquired pneumonia, right lower lobe", "community acquired pneumonia"),
                F("fever, productive cough", "fever")]
    llm = scripted(findings, {"community acquired pneumonia": "J18.9", "fever": "R50.9"},
                   critic={"R50.9": {"verdict": "integral_symptom", "rationale": "fever is part of pneumonia"}})
    out = CodingPipeline(llm).run(note("s01"))["result"]
    assert "R50.9" not in codes(out)
    rej = next(c for c in out["rejected"] if c["code"] == "R50.9")
    assert any("I.B.5" in r for r in rej["reasons"])


def test_model_assertion_without_textual_cue_is_overridden():
    # the model calls current diabetes 'history'; nothing in the sentence says so -> coded as present
    findings = [F("type 2 diabetes mellitus on insulin", "type 2 diabetes mellitus", "history")]
    res = CodingPipeline(scripted(findings, {"type 2 diabetes mellitus": "E11.9"})).run(note("s01"))
    ext = next(e for e in res["audit"].events if e["agent"] == "extractor")["findings"][0]
    assert ext["assertion"] == "present" and ext["llm_assertion"] == "history"


def test_navigated_code_needs_critic_confirmation_before_auto_finalize():
    # the live s12 failure: a test order navigated to an unrelated code and was auto-finalized
    findings = [F("Pain in left lower leg", "pain in left lower leg"), F("venous duplex ordered today", "venous duplex")]
    llm = scripted(findings, {"pain in left lower leg": "M79.662", "venous duplex": "Q43.4"},
                   critic={"Q43.4": {"verdict": "unsupported", "rationale": "an ordered test, not a condition"}})
    res = CodingPipeline(llm).run(note("s12"))
    out = res["result"]
    assert "Q43.4" not in codes(out, "accept") and out["route"] == "human_review"
    asked = [u for a, u in llm.prompts if a == "critic"]
    assert any("M79.662" in u for u in asked) and any("Q43.4" in u for u in asked)   # every navigated code checked


def test_documented_companion_is_added_by_repair():
    findings = [F("End stage renal disease", "end stage renal disease")]
    targets = {"end stage renal disease": "N18.6", "dialysis": "Z99.2"}
    res = CodingPipeline(scripted(findings, targets)).run(note("s17"))     # note says "on hemodialysis"
    assert "Z99.2" in codes(res["result"])
    assert any(e["event"] == "companion" and e["added"] == "Z99.2" for e in res["audit"].events)
