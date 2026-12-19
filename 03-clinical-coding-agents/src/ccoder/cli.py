"""Code one note from the command line.

  python -m ccoder.cli path/to/note.txt --setting outpatient
  echo "Assessment: hypertension, hyperlipidemia" | python -m ccoder.cli - --setting outpatient
"""
import argparse
import json
import sys
from pathlib import Path

from .agents.prior import LexicalPrior
from .icd import ICD10CM
from .llm import OllamaLLM
from .pipeline import CodingPipeline
from .schema import Note


def main(argv=None):
    ap = argparse.ArgumentParser(description="Multi-agent ICD-10-CM coding (local model only)")
    ap.add_argument("note", help="text file, or - for stdin")
    ap.add_argument("--setting", choices=["inpatient", "outpatient"], default="inpatient")
    ap.add_argument("--model")
    ap.add_argument("--audit", type=Path, help="append audit events (JSONL) here")
    a = ap.parse_args(argv)
    text = sys.stdin.read() if a.note == "-" else Path(a.note).read_text()
    icd = ICD10CM.load()
    res = CodingPipeline(OllamaLLM(model=a.model), prior=LexicalPrior(icd), icd=icd).run(
        Note(Path(a.note).stem if a.note != "-" else "stdin", text, a.setting))
    if a.audit:
        res["audit"].write(a.audit)
    r = res["result"]
    print(json.dumps(r, indent=2))
    print(f"\nroute: {r['route']}", file=sys.stderr)
    for c in r["codes"]:
        print(f"  {c['code']:<9} {c['status']:<7} {c['confidence']:.2f}  {c['desc'][:60]}  <- \"{c['evidence']}\"", file=sys.stderr)


if __name__ == "__main__":
    main()
