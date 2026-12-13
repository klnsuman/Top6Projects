"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import os
import time

from dotenv import load_dotenv

from .evaluation import evaluate
from .index import DEFAULT_DB, hybrid_search, index_documents, iter_benchmark_documents
from .qa import answer_question
from .vector_store import DEFAULT_EMBEDDING_MODEL, DEFAULT_VECTOR_DIR

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(prog="enterprise-search")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite index path")
    parser.add_argument("--vector-dir", default=str(DEFAULT_VECTOR_DIR), help="Chroma persistence directory")
    parser.add_argument("--vector-backend", choices=["chroma", "faiss"], default="chroma")
    parser.add_argument("--embedding-model", default=os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--reranker-model", default=os.environ.get("RERANKER_MODEL"))
    parser.add_argument("--retrieval-mode", choices=["hybrid", "keyword", "semantic"], default="hybrid")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Stream and chunk benchmark documents into local indexes")
    index_parser.add_argument("--max-docs", type=int, default=2_000, help="0 indexes the full corpus")
    index_parser.add_argument("--chunking", choices=["window", "paragraph", "sentence"], default="window")
    index_parser.add_argument("--chunk-size", type=int, default=1_000)
    index_parser.add_argument("--chunk-overlap", type=int, default=150)

    ask_parser = subparsers.add_parser("ask", help="Ask a question and return its evidence")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--top-k", type=int, default=8)
    ask_parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL"))

    eval_parser = subparsers.add_parser("evaluate", help="Measure retrieval recall, precision, and latency")
    eval_parser.add_argument("--limit", type=int, default=25, help="0 evaluates all benchmark questions")
    eval_parser.add_argument("--top-k", type=int, default=8)
    eval_parser.add_argument("--output", help="Optional JSON output file")

    question_parser = subparsers.add_parser("questions", help="Print sample benchmark questions")
    question_parser.add_argument("--limit", type=int, default=5)

    serve_parser = subparsers.add_parser("serve", help="Run the HTTP API for latency experiments")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "index":
        docs, chunks = index_documents(
            iter_benchmark_documents(args.max_docs), args.db, args.vector_dir,
            args.chunking, args.chunk_size, args.chunk_overlap, args.embedding_model, args.vector_backend,
        )
        print(f"Indexed {docs} documents as {chunks} chunks")
    elif args.command == "ask":
        started = time.perf_counter()
        evidence = hybrid_search(
            args.question, args.top_k, args.db, args.vector_dir, args.embedding_model,
            args.reranker_model, retrieval_mode=args.retrieval_mode, vector_backend=args.vector_backend,
        )
        retrieval_ms = (time.perf_counter() - started) * 1000
        print(answer_question(args.question, evidence, args.model))
        if evidence:
            print("\nSources:")
            for number, doc in enumerate(evidence, start=1):
                print(f"[Source {number}] {doc.source_type} — {doc.title} ({doc.doc_id}, {doc.chunk_id})")
        print(f"\nRetrieval latency: {retrieval_ms:.2f} ms")
    elif args.command == "evaluate":
        result = evaluate(
            args.limit, args.top_k, args.db, args.vector_dir, args.embedding_model,
            args.reranker_model, args.retrieval_mode, args.vector_backend,
        )
        output = json.dumps(result, indent=2)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(output + "\n")
        print(output)
    elif args.command == "questions":
        from datasets import load_dataset

        questions = load_dataset("onyx-dot-app/EnterpriseRAG-Bench", "questions", split="test", streaming=True)
        for number, row in enumerate(questions):
            if number >= args.limit:
                break
            print(json.dumps({"question_id": row["question_id"], "question_type": row["question_type"], "question": row["question"]}, ensure_ascii=False))
    else:
        import uvicorn

        os.environ["ENTERPRISE_RAG_DB"] = args.db
        os.environ["ENTERPRISE_RAG_VECTOR_DIR"] = args.vector_dir
        os.environ["VECTOR_BACKEND"] = args.vector_backend
        os.environ["EMBEDDING_MODEL"] = args.embedding_model
        if args.reranker_model:
            os.environ["RERANKER_MODEL"] = args.reranker_model
        uvicorn.run("enterprise_search.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
