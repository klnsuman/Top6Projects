"""Score published EnterpriseRAG-Bench leaderboard systems on *our* question slice.

The leaderboard Space publishes every system's raw answers (answers_<system>.jsonl, each with
the document_ids it retrieved). Document recall needs no LLM judge, so we can compute it for
them on exactly the questions we evaluate on, and line it up against our own numbers.

    B=https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard/resolve/main/data/raw_data
    curl -sfLO $B/answers_bm25.jsonl   # ... into data/bench_raw/leaderboard/
    python evals/compare_leaderboard.py

Caveat (state it in interviews): leaderboard systems searched the full ~500k-doc corpus; we
search an 11k-doc Confluence+Jira slice, which is easier. Their doc lists are also uncapped
(some return 10-20 docs) while we pass top-5 chunks. Compare with avg_docs in view.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from evals.metrics import context_recall  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default=str(ROOT / "data/bench/qa.jsonl"))
    ap.add_argument("--answers-dir", default=str(ROOT / "data/bench_raw/leaderboard"))
    ap.add_argument("--out", default=str(ROOT / "results/erb_bench/leaderboard_comparison.md"))
    a = ap.parse_args()

    qa = [json.loads(l) for l in open(a.qa) if l.strip()]
    gold = {q["id"]: q["gold"] for q in qa if q["gold"]}
    semantic = {q["id"] for q in qa if "semantic" in q["tags"]}

    rows = []
    for f in sorted(Path(a.answers_dir).glob("answers_*.jsonl")):
        got = {}
        for line in open(f):
            r = json.loads(line)
            got[r["question_id"]] = r.get("document_ids") or []
        rec = [context_recall(got.get(q, []), g) for q, g in gold.items()]
        sem = [context_recall(got.get(q, []), g) for q, g in gold.items() if q in semantic]
        ndocs = [len(got.get(q, [])) for q in gold]
        rows.append((f.stem.removeprefix("answers_"), sum(rec) / len(rec), sum(sem) / max(len(sem), 1),
                     sum(ndocs) / len(ndocs)))
    rows.sort(key=lambda r: -r[1])

    lines = [f"# Leaderboard systems on our slice ({len(gold)} questions with gold docs)\n",
             "Document recall computed by `evals/compare_leaderboard.py` from the published answer files.",
             "Leaderboard systems searched the full ~500k-doc corpus; we search an 11k-doc slice.\n",
             "| system | doc_recall | semantic_recall | avg_docs_returned |", "|---|---|---|---|"]
    lines += [f"| {n} | {r:.3f} | {s:.3f} | {d:.1f} |" for n, r, s, d in rows]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
