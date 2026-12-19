"""MIMIC-IV loaders. Credentialed data: you download it yourself from PhysioNet into data/mimic/ (git-ignored).

  data/mimic/note/discharge.csv.gz          MIMIC-IV-Note 2.2   (note_id, subject_id, hadm_id, ..., text)
  data/mimic/hosp/diagnoses_icd.csv.gz      MIMIC-IV 3.1 hosp   (subject_id, hadm_id, seq_num, icd_code, icd_version)
  data/mimic/splits/{train,val,test}_hadm_ids.txt   optional: published split (Nguyen et al. 2023, arXiv 2304.13998)

Without a split file the loader makes a subject-level split (a patient never appears in two splits), which is
what that benchmark does. Discharge summaries are inpatient, so setting="inpatient".

PhysioNet DUA: note text must stay on this machine. The pipeline only talks to a local Ollama (llm.py refuses
remote hosts and '-cloud' models), and results that quote evidence go to results/mimic*/ which is git-ignored.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from .icd import norm
from .schema import Note

ROOT = Path(__file__).resolve().parents[2]
MIMIC = ROOT / "data/mimic"
csv.field_size_limit(10 ** 8)


def _open(p: Path):
    return gzip.open(p, "rt", newline="") if p.suffix == ".gz" else open(p, newline="")


def load_codes(path: Path, version: int = 10) -> Dict[str, List[str]]:
    """hadm_id -> codes in seq_num order (seq 1 is the principal/first-listed diagnosis)."""
    rows = defaultdict(list)
    with _open(path) as f:
        for r in csv.DictReader(f):
            if str(r["icd_version"]) == str(version):
                rows[r["hadm_id"]].append((int(r["seq_num"]), norm(r["icd_code"])))
    return {h: [c for _, c in sorted(v)] for h, v in rows.items()}


def subject_split(subject_id: str, val: float = 0.05, test: float = 0.1) -> str:
    x = int(hashlib.sha1(subject_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if x < test else "val" if x < test + val else "train"


def load_split_ids(split: str, root: Path = MIMIC) -> Optional[set]:
    p = root / "splits" / f"{split}_hadm_ids.txt"
    return {l.strip() for l in open(p) if l.strip()} if p.exists() else None


def iter_discharge(split: str = "test", root: Path = MIMIC, limit: Optional[int] = None) -> Iterator[dict]:
    """Yields {"note": Note, "gold": [codes], "hadm_id", "subject_id"} for ICD-10 admissions in the split."""
    codes = load_codes(root / "hosp/diagnoses_icd.csv.gz")
    ids = load_split_ids(split, root)
    n = 0
    with _open(root / "note/discharge.csv.gz") as f:
        for r in csv.DictReader(f):
            h = r["hadm_id"]
            if h not in codes:
                continue
            if ids is not None and h not in ids:
                continue
            if ids is None and subject_split(r["subject_id"]) != split:
                continue
            yield {"note": Note(r["note_id"], r["text"], "inpatient"), "gold": codes[h],
                   "hadm_id": h, "subject_id": r["subject_id"]}
            n += 1
            if limit and n >= limit:
                return
