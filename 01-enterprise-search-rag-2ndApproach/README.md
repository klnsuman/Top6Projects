# Enterprise Search System (RAG)

A local RAG prototype for fragmented enterprise knowledge. EnterpriseRAG-Bench simulates Slack, Gmail, Linear, Google Drive, HubSpot, Fireflies, GitHub, Jira, and Confluence with more than 500,000 documents and 500 benchmark questions.

## Current capabilities

- Configurable fixed-window, paragraph, and sentence chunking.
- Sentence-transformer embeddings persisted in Chroma, with an embedding model-specific collection.
- FAISS is available as an alternate vector backend for storage experiments.
- SQLite FTS5 keyword search and dense semantic search, combined by reciprocal rank fusion.
- Optional cross-encoder reranking of retrieved candidates.
- Evidence excerpts passed to the answer model, valid source IDs checked in the answer, and a source list returned with every answer.
- Retrieval evaluation against expected document IDs: context recall, context precision, question-type breakdown, and steady-state retrieval p95/p99.
- FastAPI endpoint reports retrieval, generation, and total request latency for load experiments.

This is a local engineering project, not a production-ready company deployment. Production use still needs identity-aware permissions at retrieval time, connector sync and deletion handling, audit logs, observability, data retention controls, and semantic answer-quality evaluation. Citation validation enforces references to retrieved evidence and fails closed on missing or invalid labels; it cannot mathematically guarantee that a cited passage entails every claim.

## Install

From the repository root, enter this project folder:

```bash
cd 01-enterprise-search-rag-2ndApproach
python3 -m venv .venv-enterprise
source .venv-enterprise/bin/activate
pip install -r requirements.txt
```

The package loads `OPENAI_API_KEY` from the repository root `.env`. Set an answer model available to your account:

```bash
export OPENAI_MODEL="your-model-name"
```

Install the optional FAISS backend separately with `pip install -r requirements-faiss.txt`.

Optional settings are `EMBEDDING_MODEL` (defaults to `sentence-transformers/all-MiniLM-L6-v2`) and `RERANKER_MODEL` (for example, a compatible CrossEncoder model). Root `.gitignore` excludes `.env` and the project ignores generated index data.

## Build the local index

Index a small sample first. This downloads the selected benchmark documents and the embedding model on first use:

```bash
PYTHONPATH=src python -m enterprise_search.cli index --max-docs 2000
```

Try the chunking experiments with separate SQLite and Chroma paths so each run has a clean index:

```bash
PYTHONPATH=src python -m enterprise_search.cli --db data/paragraph.sqlite3 --vector-dir data/chroma-paragraph index --max-docs 2000 --chunking paragraph --chunk-size 1200 --chunk-overlap 150
PYTHONPATH=src python -m enterprise_search.cli --db data/sentence.sqlite3 --vector-dir data/chroma-sentence index --max-docs 2000 --chunking sentence --chunk-size 1200 --chunk-overlap 150
```

For a FAISS comparison, provide a separate vector directory and add `--vector-backend faiss` to both index and query commands.

Index the full corpus with `--max-docs 0`. This requires substantial disk space and indexing time. Benchmark documents remain local under `data/` and are excluded from source control.

## Ask questions

```bash
PYTHONPATH=src python -m enterprise_search.cli ask "What is the current rollout plan for Project Atlas?"
```

Run a lexical baseline or semantic-only search, or enable the reranker:

```bash
PYTHONPATH=src python -m enterprise_search.cli --retrieval-mode keyword ask "When does the rollout start?"
PYTHONPATH=src python -m enterprise_search.cli --retrieval-mode semantic ask "When does the rollout start?"
PYTHONPATH=src python -m enterprise_search.cli --reranker-model "your-cross-encoder-model" ask "When does the rollout start?"
PYTHONPATH=src python -m enterprise_search.cli --vector-backend faiss --vector-dir data/faiss ask "When does the rollout start?"
```

`--top-k` controls returned evidence. `--embedding-model` selects the embedding model and the matching Chroma collection. Keep the same chunking, candidate count, and corpus when comparing retrieval methods.

## Evaluate retrieval quality and latency

```bash
PYTHONPATH=src python -m enterprise_search.cli evaluate --limit 25 --top-k 8 --output data/eval-hybrid.json
PYTHONPATH=src python -m enterprise_search.cli --retrieval-mode keyword evaluate --limit 25 --output data/eval-keyword.json
PYTHONPATH=src python -m enterprise_search.cli --reranker-model "your-cross-encoder-model" evaluate --limit 25 --output data/eval-reranked.json
```

Use `--limit 0` for all benchmark questions. Context recall/precision are document-level against `expected_doc_ids`; p95/p99 here measure steady-state retrieval latency and exclude answer generation. Evaluation does not pass gold answers or IDs to the index or generator. You can export a JSON result for each experiment and compare it across chunking, embedding, fusion, and reranking choices.

## Run the API and measure request latency

```bash
PYTHONPATH=src python -m enterprise_search.cli serve --host 127.0.0.1 --port 8000
```

Then send a query:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the rollout plan for Project Atlas?","top_k":8}'
```

The response includes source metadata and retrieval, generation, and total latency. Use an HTTP load generator such as `hey` or `wrk` against `/query` to measure concurrent end-to-end p95/p99 on your machine. The API is synchronous and intended for local experiments; harden concurrency, timeouts, quotas, and access control before exposing it.

## Dataset and citation

EnterpriseRAG-Bench is released under MIT. It has roughly 512,000 documents and 500 questions, including answer document IDs, gold answers, and question categories. Its repository explicitly says benchmark data must not appear in training corpora. See the [dataset card](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench), [benchmark repository](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), and [paper](https://arxiv.org/abs/2605.05253).
