"""Small HTTP surface for end-to-end and tail-latency experiments."""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .index import DEFAULT_DB, hybrid_search
from .qa import answer_question
from .vector_store import DEFAULT_VECTOR_DIR

app = FastAPI(title="Enterprise Search", version="0.2.0")


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)
    top_k: int = Field(default=8, ge=1, le=20)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query")
def query(request: QueryRequest) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        retrieval_started = time.perf_counter()
        evidence = hybrid_search(
            request.question,
            request.top_k,
            os.environ.get("ENTERPRISE_RAG_DB", str(DEFAULT_DB)),
            os.environ.get("ENTERPRISE_RAG_VECTOR_DIR", str(DEFAULT_VECTOR_DIR)),
            os.environ.get("EMBEDDING_MODEL"),
            os.environ.get("RERANKER_MODEL"),
            retrieval_mode=os.environ.get("RETRIEVAL_MODE", "hybrid"),
            vector_backend=os.environ.get("VECTOR_BACKEND", "chroma"),
        )
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        generation_started = time.perf_counter()
        answer = answer_question(request.question, evidence)
        generation_ms = (time.perf_counter() - generation_started) * 1000
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "answer": answer,
        "sources": [
            {"citation": f"Source {index}", "doc_id": doc.doc_id, "source_type": doc.source_type,
             "title": doc.title, "chunk_id": doc.chunk_id, "excerpt": doc.content}
            for index, doc in enumerate(evidence, start=1)
        ],
        "timings_ms": {
            "retrieval": round(retrieval_ms, 2),
            "generation": round(generation_ms, 2),
            "total": round((time.perf_counter() - started) * 1000, 2),
        },
    }
