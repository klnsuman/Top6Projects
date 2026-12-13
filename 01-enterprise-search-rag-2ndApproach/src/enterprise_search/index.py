"""Chunk indexing and retrieval over lexical and semantic stores."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .chunking import chunk_text
from .vector_store import DEFAULT_VECTOR_DIR, SemanticStore

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "enterprise_rag.sqlite3"
DATASET_ID = "onyx-dot-app/EnterpriseRAG-Bench"


@dataclass(frozen=True)
class RetrievedDocument:
    chunk_id: str
    doc_id: str
    source_type: str
    title: str
    content: str
    score: float


def connect(db_path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS chunks (
        chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, source_type TEXT NOT NULL,
        title TEXT NOT NULL, chunk_index INTEGER NOT NULL, content TEXT NOT NULL
    )""")
    conn.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS chunk_search USING fts5(
        chunk_id UNINDEXED, doc_id UNINDEXED, source_type UNINDEXED,
        title, content, tokenize='unicode61 remove_diacritics 2'
    )""")
    return conn


def iter_benchmark_documents(limit: int = 2_000) -> Iterator[dict[str, Any]]:
    """Stream documents so the full corpus does not have to fit in memory."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install project requirements first: pip install -r enterprise_search/requirements.txt") from exc
    dataset = load_dataset(DATASET_ID, "documents", split="test", streaming=True)
    for index, row in enumerate(dataset):
        if limit > 0 and index >= limit:
            break
        yield row


def _to_chunks(row: dict[str, Any], strategy: str, size: int, overlap: int) -> list[dict[str, Any]]:
    doc_id = str(row.get("doc_id", "")).strip()
    content = str(row.get("content", "")).strip()
    if not doc_id or not content:
        return []
    source_type = str(row.get("source_type", "unknown"))
    title = str(row.get("title", "Untitled"))
    pieces = chunk_text(content, strategy=strategy, size=size, overlap=overlap)
    return [
        {
            "chunk_id": f"{doc_id}:{index}", "doc_id": doc_id,
            "source_type": source_type, "title": title,
            "chunk_index": index, "content": piece,
        }
        for index, piece in enumerate(pieces)
    ]


def index_documents(
    rows: Iterable[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB,
    vector_dir: str | Path = DEFAULT_VECTOR_DIR,
    strategy: str = "window",
    chunk_size: int = 1_000,
    chunk_overlap: int = 150,
    embedding_model: str | None = None,
    vector_backend: str = "chroma",
    batch_size: int = 128,
) -> tuple[int, int]:
    conn = connect(db_path)
    semantic = SemanticStore(vector_dir, embedding_model, vector_backend)
    docs_indexed = chunks_indexed = 0
    pending: list[dict[str, Any]] = []
    try:
        for row in rows:
            chunks = _to_chunks(row, strategy, chunk_size, chunk_overlap)
            if not chunks:
                continue
            docs_indexed += 1
            with conn:
                for item in chunks:
                    conn.execute(
                        "INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?)",
                        (item["chunk_id"], item["doc_id"], item["source_type"], item["title"], item["chunk_index"], item["content"]),
                    )
                    conn.execute("DELETE FROM chunk_search WHERE chunk_id = ?", (item["chunk_id"],))
                    conn.execute(
                        "INSERT INTO chunk_search VALUES(?,?,?,?,?)",
                        (item["chunk_id"], item["doc_id"], item["source_type"], item["title"], item["content"]),
                    )
            pending.extend(chunks)
            if len(pending) >= batch_size:
                semantic.upsert(pending)
                chunks_indexed += len(pending)
                pending.clear()
        if pending:
            semantic.upsert(pending)
            chunks_indexed += len(pending)
    finally:
        conn.close()
    return docs_indexed, chunks_indexed


def _keyword_search(query: str, top_k: int, db_path: str | Path) -> list[dict[str, Any]]:
    terms = [term.replace('"', '""') for term in query.split() if term.strip()]
    if not terms:
        return []
    match_query = " OR ".join(f'"{term}"' for term in terms)
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """SELECT chunk_id, doc_id, source_type, title, chunk_index, content,
                      bm25(chunk_search) AS score
               FROM chunk_search WHERE chunk_search MATCH ? ORDER BY score LIMIT ?""",
            (match_query, max(1, top_k)),
        ).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return []
        raise
    finally:
        conn.close()


@lru_cache(maxsize=4)
def _semantic_store(path: str, model_name: str | None, backend: str) -> SemanticStore:
    return SemanticStore(path, model_name, backend)


@lru_cache(maxsize=2)
def _cross_encoder(model_name: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError("Install sentence-transformers to use a cross-encoder reranker") from exc
    return CrossEncoder(model_name)


def hybrid_search(
    query: str,
    top_k: int = 8,
    db_path: str | Path = DEFAULT_DB,
    vector_dir: str | Path = DEFAULT_VECTOR_DIR,
    embedding_model: str | None = None,
    reranker_model: str | None = None,
    candidate_k: int = 30,
    retrieval_mode: str = "hybrid",
    vector_backend: str = "chroma",
) -> list[RetrievedDocument]:
    """Fuse FTS5 and Chroma rankings with RRF, then optionally rerank."""
    if not query.strip():
        return []
    if retrieval_mode not in {"hybrid", "keyword", "semantic"}:
        raise ValueError("retrieval_mode must be hybrid, keyword, or semantic")
    lexical = _keyword_search(query, candidate_k, db_path) if retrieval_mode in {"hybrid", "keyword"} else []
    semantic = _semantic_store(str(vector_dir), embedding_model, vector_backend).search(query, candidate_k, db_path) if retrieval_mode in {"hybrid", "semantic"} else []
    by_id: dict[str, dict[str, Any]] = {}
    rrf: defaultdict[str, float] = defaultdict(float)
    for results in (lexical, semantic):
        for rank, row in enumerate(results, start=1):
            chunk_id = row["chunk_id"]
            by_id[chunk_id] = row
            rrf[chunk_id] += 1.0 / (60 + rank)
    ranked_ids = sorted(rrf, key=rrf.get, reverse=True)[:max(top_k, candidate_k if reranker_model else top_k)]
    fused = [by_id[chunk_id] | {"score": rrf[chunk_id]} for chunk_id in ranked_ids]
    if reranker_model and fused:
        reranker = _cross_encoder(reranker_model)
        scores = reranker.predict([(query, row["content"]) for row in fused], show_progress_bar=False)
        fused = [row | {"score": float(score)} for row, score in zip(fused, scores)]
        fused.sort(key=lambda row: row["score"], reverse=True)
    return [RetrievedDocument(**{key: row[key] for key in RetrievedDocument.__dataclass_fields__}) for row in fused[:top_k]]
