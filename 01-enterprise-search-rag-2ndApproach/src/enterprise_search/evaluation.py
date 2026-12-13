"""Retrieval recall, precision, and tail-latency evaluation."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from statistics import mean
from typing import Any

from .index import DEFAULT_DB, hybrid_search
from .vector_store import DEFAULT_VECTOR_DIR


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def evaluate(
    limit: int = 25,
    top_k: int = 8,
    db_path: str = str(DEFAULT_DB),
    vector_dir: str = str(DEFAULT_VECTOR_DIR),
    embedding_model: str | None = None,
    reranker_model: str | None = None,
    retrieval_mode: str = "hybrid",
    vector_backend: str = "chroma",
) -> dict[str, Any]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install project requirements first: pip install -r enterprise_search/requirements.txt") from exc
    questions = load_dataset("onyx-dot-app/EnterpriseRAG-Bench", "questions", split="test", streaming=True)
    latencies_ms: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []
    categories: defaultdict[str, list[dict[str, float]]] = defaultdict(list)
    records = []

    # Load the encoder before timing the measured requests; report steady-state query latency.
    warmup = hybrid_search("warmup query", 1, db_path, vector_dir, embedding_model, reranker_model, retrieval_mode=retrieval_mode, vector_backend=vector_backend)
    del warmup
    for index, row in enumerate(questions):
        if limit > 0 and index >= limit:
            break
        start = time.perf_counter()
        found = hybrid_search(row["question"], top_k, db_path, vector_dir, embedding_model, reranker_model, retrieval_mode=retrieval_mode, vector_backend=vector_backend)
        latency = (time.perf_counter() - start) * 1000
        latencies_ms.append(latency)

        expected = set(row.get("expected_doc_ids") or [])
        retrieved = {doc.doc_id for doc in found}
        relevant_retrieved = expected & retrieved
        recall = len(relevant_retrieved) / len(expected) if expected else None
        precision = len(relevant_retrieved) / len(retrieved) if retrieved and expected else (0.0 if expected else None)
        if expected:
            recalls.append(recall)
            precisions.append(precision)
        category = str(row.get("question_type", "unknown"))
        if expected:
            categories[category].append({"recall": recall, "precision": precision})
        records.append({
            "question_id": row.get("question_id"), "question_type": category,
            "context_recall": recall, "context_precision": precision, "latency_ms": latency,
            "expected_docs": len(expected), "retrieved_docs": len(retrieved),
        })

    return {
        "questions_evaluated": len(records),
        "questions_with_document_labels": len(recalls),
        "context_recall_mean": mean(recalls) if recalls else 0.0,
        "context_precision_mean": mean(precisions) if precisions else 0.0,
        "retrieval_latency_ms_p95": _percentile(latencies_ms, 0.95),
        "retrieval_latency_ms_p99": _percentile(latencies_ms, 0.99),
        "retrieval_latency_ms_mean": mean(latencies_ms) if latencies_ms else 0.0,
        "by_question_type": {
            category: {
                "count": len(values),
                "context_recall_mean": mean(value["recall"] for value in values),
                "context_precision_mean": mean(value["precision"] for value in values),
            }
            for category, values in categories.items()
        },
        "records": records,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate hybrid retrieval against EnterpriseRAG-Bench labels")
    parser.add_argument("--limit", type=int, default=25, help="Number of benchmark questions; 0 means all")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--vector-dir", default=str(DEFAULT_VECTOR_DIR))
    parser.add_argument("--embedding-model")
    parser.add_argument("--reranker-model")
    parser.add_argument("--retrieval-mode", choices=["hybrid", "keyword", "semantic"], default="hybrid")
    parser.add_argument("--vector-backend", choices=["chroma", "faiss"], default="chroma")
    parser.add_argument("--output", help="Optional JSON output file")
    args = parser.parse_args()
    result = evaluate(args.limit, args.top_k, args.db, args.vector_dir, args.embedding_model, args.reranker_model, args.retrieval_mode, args.vector_backend)
    output = json.dumps(result, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
