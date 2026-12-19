"""Write answers in EnterpriseRAG-Bench's submission format so its official LLM judge
(correctness / completeness / document recall / invalid docs) can score this system:

    python evals/export_erb_answers.py --data data/bench --out results/erb_bench/answers.jsonl
    # then, in a clone of onyx-dot-app/EnterpriseRAG-Bench (needs LLM_PROVIDER / LLM_API_KEY):
    python -m src.scripts.answer_evaluation.metrics_based_eval --answers-file <answers.jsonl>

Each line: {"question_id": ..., "answer": ..., "document_ids": [...]}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from esearch import SearchEngine, Settings  # noqa: E402
from esearch.ingest import load_corpus, load_qa  # noqa: E402
from evals.metrics import dedupe_keep_order  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/bench"))
    ap.add_argument("--out", default=str(ROOT / "results/erb_bench/answers.jsonl"))
    ap.add_argument("--embedder", default="hashing")
    ap.add_argument("--generator", default="extractive")
    a = ap.parse_args()

    engine = SearchEngine(Settings.from_env(embedder=a.embedder, generator=a.generator)).index(
        load_corpus(Path(a.data) / "corpus.jsonl"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for item in load_qa(Path(a.data) / "qa.jsonl"):
            ans = engine.answer(item["q"])
            docs = dedupe_keep_order([c.chunk.doc_id for c in ans.contexts])
            f.write(json.dumps({"question_id": item["id"], "answer": ans.text, "document_ids": docs}) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
