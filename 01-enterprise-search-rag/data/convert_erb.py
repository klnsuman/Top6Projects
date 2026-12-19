"""Convert EnterpriseRAG-Bench (onyx-dot-app/EnterpriseRAG-Bench) slices into our schema.

The benchmark ships ~500k docs as .txt files named `dsid_<id>__<slug>.txt` (first line = title)
inside per-source zips, plus questions.jsonl. We evaluate on a *slice*: only questions whose
gold docs all come from the sources we downloaded are kept, so recall is not capped by
missing documents. "info_not_found" questions are kept too (they have no gold docs: the
system should refuse).

    mkdir -p data/bench_raw && cd data/bench_raw
    gh release download v1.0.0 -R onyx-dot-app/EnterpriseRAG-Bench \
        -p 'confluence_slice_*.zip' -p 'jira_slice_*.zip' -p questions.jsonl
    for z in *.zip; do unzip -q -o "$z" -d "${z%.zip}"; done
    cd ../.. && python data/convert_erb.py data/bench_raw data/bench --sources confluence jira
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", help="dir with unzipped slices + questions.jsonl")
    ap.add_argument("out")
    ap.add_argument("--sources", nargs="+", default=["confluence", "jira"])
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(a.sources)

    n_docs, doc_ids = 0, set()
    with open(out / "corpus.jsonl", "w") as dst:
        for f in sorted(raw.rglob("*.txt")):
            source = f.parent.name
            if source not in wanted:
                continue
            doc_id = f.name.split("__", 1)[0]
            title, _, body = f.read_text(errors="replace").partition("\n")
            # "erb-" prefix: not a key in ingest.NORMALIZERS, so records load as-is.
            dst.write(json.dumps({"doc_id": doc_id, "source": f"erb-{source}", "title": title.strip(),
                                  "text": body.strip(), "url": f"erb://{source}/{f.name}"}) + "\n")
            doc_ids.add(doc_id)
            n_docs += 1

    kept = 0
    with open(raw / "questions.jsonl") as src, open(out / "qa.jsonl", "w") as dst:
        for line in src:
            r = json.loads(line)
            gold, qtype = r["expected_doc_ids"], r["question_type"]
            if qtype == "high_level":          # no gold docs and not a refusal case
                continue
            if gold and not (set(r["source_types"]) <= wanted and set(gold) <= doc_ids):
                continue
            tags = [qtype] + (["unanswerable"] if not gold else [])
            dst.write(json.dumps({"id": r["question_id"], "q": r["question"], "gold": gold,
                                  "answer": r["gold_answer"], "facts": r.get("answer_facts", []),
                                  "tags": tags}) + "\n")
            kept += 1
    print(f"{n_docs} docs, {kept} questions -> {out}")


if __name__ == "__main__":
    main()
