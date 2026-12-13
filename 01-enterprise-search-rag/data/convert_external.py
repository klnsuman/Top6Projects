"""Convert an external benchmark (e.g. an Enterprise RAG benchmark export) into our schema.

Benchmarks ship in different shapes, so field names are flags instead of hard-coded.
Check the dataset card for the real names, then e.g.:

    python data/convert_external.py raw_docs.jsonl raw_qa.jsonl data/bench \
        --doc-id id --doc-text content --doc-title title --doc-source source_type \
        --q-text question --q-gold supporting_doc_ids

Output: data/bench/corpus.jsonl + data/bench/qa.jsonl, ready for evals/run_eval.py --data data/bench
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs"); ap.add_argument("qa"); ap.add_argument("out")
    ap.add_argument("--doc-id", default="id"); ap.add_argument("--doc-text", default="text")
    ap.add_argument("--doc-title", default="title"); ap.add_argument("--doc-source", default="source")
    ap.add_argument("--doc-url", default="url")
    ap.add_argument("--q-text", default="question"); ap.add_argument("--q-gold", default="gold_doc_ids")
    ap.add_argument("--q-answer", default="answer")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(a.docs) as src, open(out / "corpus.jsonl", "w") as dst:
        for line in src:
            r = json.loads(line)
            # "source" is prefixed so the normalizer treats it as already-normalized.
            dst.write(json.dumps({
                "doc_id": str(r[a.doc_id]), "source": f"ext:{r.get(a.doc_source, 'doc')}",
                "title": r.get(a.doc_title, "") or str(r[a.doc_id]), "text": r[a.doc_text],
                "url": r.get(a.doc_url, ""),
            }) + "\n")
    with open(a.qa) as src, open(out / "qa.jsonl", "w") as dst:
        for i, line in enumerate(src):
            r = json.loads(line)
            gold = r.get(a.q_gold, [])
            dst.write(json.dumps({
                "id": f"q{i:05d}", "q": r[a.q_text], "gold": [str(g) for g in (gold if isinstance(gold, list) else [gold])],
                "answer": r.get(a.q_answer, ""), "tags": r.get("tags", []),
            }) + "\n")
    print(f"converted -> {out}")


if __name__ == "__main__":
    main()
