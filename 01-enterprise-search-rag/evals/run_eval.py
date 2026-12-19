"""Experiment grid: chunker x embedder x retrieval mode x reranker.

    python evals/run_eval.py                              # offline grid on the sample data
    python evals/run_eval.py --embedders hashing bge-small --rerankers lexical cross-encoder
    python evals/run_eval.py --generator claude --only-best   # end-to-end with Claude

Writes results/experiments.md (one row per config) and results/best_by_tag.md.
"""
from __future__ import annotations

import argparse
import itertools
import math
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from esearch import SearchEngine, Settings  # noqa: E402
from esearch.citations import NOT_FOUND  # noqa: E402
from esearch.ingest import load_corpus, load_qa  # noqa: E402
from evals.metrics import (citation_precision, context_precision, context_recall,  # noqa: E402
                           dedupe_keep_order, keyword_answer_score, mrr, nanmean, ndcg, percentile)


def evaluate(engine: SearchEngine, qa):
    rows = []
    for item in qa:
        ans = engine.answer(item["q"], item.get("user_groups"))
        ranked_docs = dedupe_keep_order([c.chunk.doc_id for c in ans.contexts])
        gold = item["gold"]
        refused = ans.text == NOT_FOUND
        rows.append({
            "tags": item.get("tags", []),
            "recall": context_recall(ranked_docs, gold),
            "precision": context_precision(ranked_docs, gold),
            "mrr": mrr(ranked_docs, gold) if gold else float("nan"),
            "ndcg": ndcg(ranked_docs, gold),
            "answer": keyword_answer_score(ans.text, item.get("answer", "")) if gold else float("nan"),
            "cite_prec": citation_precision([c.doc_id for c in ans.citations], gold),
            "grounded": float(ans.grounded),
            # unanswerable questions: success == refusal
            "refusal_ok": float(refused) if not gold else float("nan"),
            "latency": ans.timings_ms["total_ms"],
        })
    return rows


def summarize(rows):
    lat = [r["latency"] for r in rows]
    out = {k: nanmean([r[k] for r in rows]) for k in
           ("recall", "precision", "mrr", "ndcg", "answer", "cite_prec", "grounded", "refusal_ok")}
    out.update(p50=percentile(lat, 50), p95=percentile(lat, 95), p99=percentile(lat, 99))
    return out


def fmt(x):
    return "–" if isinstance(x, float) and math.isnan(x) else (f"{x:.3f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/sample"))
    ap.add_argument("--chunkers", nargs="*", default=["fixed", "recursive", "source_aware"])
    ap.add_argument("--embedders", nargs="*", default=["hashing"])
    ap.add_argument("--modes", nargs="*", default=["bm25", "dense", "hybrid"])
    ap.add_argument("--rerankers", nargs="*", default=["none", "lexical"])
    ap.add_argument("--generator", default="extractive")
    ap.add_argument("--chunk-size", type=int, default=120)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=3, help="repeat QA set to stabilise latency percentiles")
    ap.add_argument("--out", default=str(ROOT / "results"), help="where to write the markdown tables")
    args = ap.parse_args()

    docs = load_corpus(Path(args.data) / "corpus.jsonl")
    qa = load_qa(Path(args.data) / "qa.jsonl")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    header = ["chunker", "embedder", "mode", "reranker", "ctx_recall", "ctx_precision", "MRR", "nDCG@5",
              "answer_kw", "cite_prec", "refusal_ok", "p50_ms", "p95_ms", "p99_ms"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    results = []
    for chunker, emb, mode, rr in itertools.product(args.chunkers, args.embedders, args.modes, args.rerankers):
        t0 = time.perf_counter()
        s = Settings(chunker=chunker, embedder=emb, retrieval_mode=mode, reranker=rr,
                     generator=args.generator, chunk_size=args.chunk_size, top_k=args.top_k)
        engine = SearchEngine(s).index(docs)
        index_s = time.perf_counter() - t0
        rows = [r for _ in range(args.repeat) for r in evaluate(engine, qa)]
        m = summarize(rows)
        results.append(((chunker, emb, mode, rr), m, rows))
        lines.append("| " + " | ".join([chunker, emb, mode, rr] + [fmt(m[k]) for k in
                     ("recall", "precision", "mrr", "ndcg", "answer", "cite_prec", "refusal_ok", "p50", "p95", "p99")]) + " |")
        print(lines[-1], f"(index {index_s:.0f}s)", flush=True)

    (out_dir / "experiments.md").write_text(
        f"# Experiment grid ({len(docs)} docs, {len(qa)} questions, generator={args.generator})\n\n"
        + "\n".join(lines) + "\n")

    # Best config = highest recall, then precision, then answer accuracy, then lowest p95.
    best_cfg, _, best_rows = max(results, key=lambda r: (round(r[1]["recall"], 3), round(r[1]["precision"], 3),
                                                         round(r[1]["answer"], 3), -r[1]["p95"]))
    tags = sorted({t for r in best_rows for t in r["tags"]})
    tlines = [f"# Best config {best_cfg} — metrics by question type\n",
              "| tag | n | ctx_recall | ctx_precision | answer_kw | refusal_ok |", "|---|---|---|---|---|---|"]
    for t in tags:
        sub = [r for r in best_rows if t in r["tags"]]
        sm = summarize(sub)
        tlines.append(f"| {t} | {len(sub) // args.repeat} | {fmt(sm['recall'])} | {fmt(sm['precision'])} | "
                      f"{fmt(sm['answer'])} | {fmt(sm['refusal_ok'])} |")
    (out_dir / "best_by_tag.md").write_text("\n".join(tlines) + "\n")
    print("\n" + "\n".join(tlines))
    print(f"\nwrote {out_dir/'experiments.md'} and {out_dir/'best_by_tag.md'}")


if __name__ == "__main__":
    main()
