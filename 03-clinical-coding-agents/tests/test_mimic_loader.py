"""The MIMIC loader against a tiny fake in the exact MIMIC-IV / MIMIC-IV-Note file layout (no real data)."""
import csv
import gzip

from ccoder.agents.prior import TfidfPrior
from ccoder.mimic import iter_discharge, load_codes, subject_split


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fake_mimic(root, n=40):
    notes, dx = [], []
    for i in range(n):
        sid, hid = str(10000000 + i), str(20000000 + i)
        htn = i % 2 == 0
        notes.append([f"{sid}-DS-1", sid, hid, "DS", "1", "2150-01-01", "2150-01-02",
                      "Discharge Diagnoses: " + ("hypertension, " if htn else "") + "pneumonia"])
        dx += [[sid, hid, 1, "J189", 10]] + ([[sid, hid, 2, "I10", 10]] if htn else []) + [[sid, hid, 3, "4019", 9]]
    write(root / "note/discharge.csv.gz",
          ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text"], notes)
    write(root / "hosp/diagnoses_icd.csv.gz", ["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"], dx)


def test_codes_are_icd10_only_dotted_and_in_seq_order(tmp_path):
    fake_mimic(tmp_path)
    codes = load_codes(tmp_path / "hosp/diagnoses_icd.csv.gz")
    assert codes["20000000"] == ["J18.9", "I10"]          # ICD-9 row dropped, seq order kept


def test_subject_level_split_never_leaks_a_patient(tmp_path):
    fake_mimic(tmp_path, n=200)
    seen = {}
    for split in ("train", "val", "test"):
        for it in iter_discharge(split, root=tmp_path):
            assert seen.setdefault(it["subject_id"], split) == split
            assert it["note"].setting == "inpatient"
    assert set(seen.values()) == {"train", "val", "test"}
    assert subject_split("10000001") == subject_split("10000001")   # deterministic


def test_published_split_file_wins(tmp_path):
    fake_mimic(tmp_path)
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits/test_hadm_ids.txt").write_text("20000003\n20000004\n")
    assert [it["hadm_id"] for it in iter_discharge("test", root=tmp_path)] == ["20000003", "20000004"]


def test_tfidf_prior_trains_and_predicts(tmp_path):
    fake_mimic(tmp_path)
    items = list(iter_discharge("train", root=tmp_path)) + list(iter_discharge("test", root=tmp_path))
    TfidfPrior.train([i["note"].text for i in items], [i["gold"] for i in items], 5, tmp_path / "p.pkl", n_jobs=1)
    pred = {p.code: p.prob for p in TfidfPrior(tmp_path / "p.pkl").predict("Discharge Diagnoses: hypertension, pneumonia")}
    assert pred["I10"] > 0.5 and pred["J18.9"] > 0.5
