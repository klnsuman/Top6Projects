"""Tail-latency benchmark (p50 / p95 / p99) under concurrency.

    python evals/latency_bench.py --requests 500 --concurrency 8           # in-process engine
    python evals/latency_bench.py --url http://localhost:8000 --requests 500 # against the API

Why tail latency? Averages hide pain. If p99 = 4s, 1 in 100 employees waits 4s+, and a page
that fans out to several searches hits that tail far more often than 1%.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from esearch import SearchEngine, Settings  # noqa: E402
from esearch.ingest import load_corpus, load_qa  # noqa: E402
from evals.metrics import percentile  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/sample"))
    ap.add_argument("--url", default=None)
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    questions = [q["q"] for q in load_qa(Path(args.data) / "qa.jsonl")]
    random.seed(7)
    workload = [random.choice(questions) for _ in range(args.requests)]

    if args.url:
        def call(q):
            t0 = time.perf_counter()
            req = urllib.request.Request(f"{args.url}/ask", data=json.dumps({"question": q}).encode(),
                                         headers={"Content-Type": "application/json"})
            body = json.loads(urllib.request.urlopen(req, timeout=60).read())
            return (time.perf_counter() - t0) * 1000, body["timings_ms"]
    else:
        engine = SearchEngine(Settings.from_env()).index(load_corpus(Path(args.data) / "corpus.jsonl"))

        def call(q):
            t0 = time.perf_counter()
            ans = engine.answer(q)
            return (time.perf_counter() - t0) * 1000, ans.timings_ms

    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(call, workload))
    wall = time.perf_counter() - t0

    e2e = [r[0] for r in results]
    print(f"requests={len(e2e)} concurrency={args.concurrency} throughput={len(e2e)/wall:.1f} req/s")
    print(f"end-to-end   p50={percentile(e2e,50)}ms  p95={percentile(e2e,95)}ms  p99={percentile(e2e,99)}ms")
    stages = sorted({k for _, t in results for k in t if k != "total_ms"})
    for st in stages:
        vals = [t[st] for _, t in results if st in t]
        print(f"  {st:<14} p50={percentile(vals,50):>8}  p95={percentile(vals,95):>8}  p99={percentile(vals,99):>8}")


if __name__ == "__main__":
    main()
