"""FastAPI service.  Run:  uvicorn esearch.api:app --port 8000   (with PYTHONPATH=src)

POST /ask     {"question": "...", "user_groups": ["eng"]}  -> answer + citations + per-stage timings
GET  /health  liveness
GET  /metrics rolling p50/p95/p99 of total latency (what you'd export to Prometheus)
"""
from __future__ import annotations

import os
import threading
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import Settings
from .ingest import load_corpus
from .pipeline import SearchEngine

CORPUS = Path(os.getenv("ESEARCH_CORPUS", Path(__file__).resolve().parents[2] / "data/sample/corpus.jsonl"))

app = FastAPI(title="Enterprise Search (Production RAG)")
engine = SearchEngine(Settings.from_env()).index(load_corpus(CORPUS))   # index once at startup
_latencies: deque = deque(maxlen=5000)
_lock = threading.Lock()


class AskRequest(BaseModel):
    question: str
    user_groups: Optional[List[str]] = None


@app.post("/ask")
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(400, "empty question")
    ans = engine.answer(req.question, req.user_groups)
    with _lock:
        _latencies.append(ans.timings_ms["total_ms"])
    return {
        "answer": ans.text,
        "grounded": ans.grounded,
        "citations": [asdict(c) for c in ans.citations],
        "timings_ms": ans.timings_ms,
    }


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(engine.chunks)}


@app.get("/metrics")
def metrics():
    with _lock:
        data = list(_latencies)
    if not data:
        return {"n": 0}
    return {"n": len(data), **{f"p{p}_ms": round(float(np.percentile(data, p)), 2) for p in (50, 95, 99)}}
