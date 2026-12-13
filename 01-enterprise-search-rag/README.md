# 01 · Enterprise Search System (Production RAG)

An internal Q&A engine over **fragmented company knowledge** (Slack, Jira, Confluence, email) that
**cites its sources for every sentence**. If it can't cite it, it won't say it.

> Built as a portfolio project for Agentic AI / LLM Engineer roles. Everything runs **offline with
> only `numpy`**; real models (BGE embeddings, cross-encoder reranker, FAISS, Claude) switch on with one setting.

**Docs:** [Architecture & flow diagrams](docs/ARCHITECTURE.md) · [Interview Q&A with code links](docs/INTERVIEW_QA.md)

---

## What it does

```text
$ python -m esearch.cli "What was the root cause of OPS-1423?"

Comment (dev.k): Root cause: the new fraud-check call was synchronous and had no timeout. [S1]

  [S1] jira  OPS-1423: Checkout API p99 latency spike  https://jira.lumora.example/browse/OPS-1423

grounded=True  timings={'bm25_ms': 0.02, 'dense_ms': 0.08, 'fusion_ms': 0.01, 'rerank_ms': 0.2, 'generate_ms': 0.05, 'total_ms': 0.45}
```

```text
$ python -m esearch.cli "What is the salary band for a Senior Software Engineer?" --groups eng
I could not find this in the knowledge base.          <- ACL: eng can't see HR docs, so the system refuses

$ python -m esearch.cli "What is the salary band for a Senior Software Engineer?" --groups hr
Senior Software Engineer (L5) base salary band is 185,000 to 225,000 USD. [S1]
```

## How it flows

```mermaid
flowchart LR
    subgraph Offline["Offline indexing"]
        S[Slack / Jira / Confluence / Email] --> N[Normalize to one Document schema<br/>+ dedupe + ACL groups]
        N --> C[Chunk<br/>fixed / recursive / source-aware]
        C --> B[(BM25 inverted index)]
        C --> E[Embed] --> V[(Vector store<br/>numpy / FAISS)]
    end
    subgraph Online["Online query"]
        Q[Question + user groups] --> F{ACL filter}
        F --> B2[BM25 top-30]
        F --> D2[Dense top-30]
        B2 & D2 --> R[RRF fusion] --> RR[Re-rank to top-5]
        RR --> G[LLM answer with S-number markers]
        G --> CK{Citation check:<br/>valid? supported?}
        CK -- fail, 1 retry --> G
        CK -- pass --> A[Answer + citations + timings]
        CK -- still fails --> X[Drop unsupported sentences<br/>or refuse]
    end
    B -.-> B2
    V -.-> D2
```

More diagrams (request sequence, eval loop, deployment): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Results (sample corpus, reproducible with `make eval`)

199 docs (22 that hold answers + ~180 hard-negative distractors), 25 labelled questions covering exact-ID lookups,
paraphrases, outdated-vs-current policy conflicts, ACL-restricted docs, multi-hop and unanswerable questions.
Top-k = 3. Full grid: [results/experiments.md](results/experiments.md).

| Chunker | Retrieval | Reranker | Context recall | Context precision | Answer accuracy | Refusal accuracy | p95 (retrieval + gen) |
|---|---|---|---|---|---|---|---|
| fixed | hybrid | none | 0.957 | 0.906 | 0.629 | 1.00 | 0.19 ms |
| recursive | hybrid | none | 0.957 | 0.906 | 0.922 | 1.00 | 0.23 ms |
| **source-aware** | **hybrid** | **lexical** | **1.000** | **0.949** | **0.966** | **1.00** | 0.56 ms |

**What the experiments showed**
- **Chunking mattered most.** Source-aware chunking (keep each Slack message or Jira comment whole, and put a
  `[source] title` header on every chunk) raised answer accuracy from **0.63 to 0.97**. Fixed windows cut
  "Root cause: …" away from the ticket ID it belongs to.
- **Hybrid + reranker gave the best recall and precision together.** On this small synthetic set with the offline
  hashing embedder, plain BM25 is already strong. Expect dense retrieval to matter more with a real embedder
  (`make eval-full`) on real paraphrase-heavy data.
- **Unanswerable and ACL-blocked questions are refused 100% of the time**, because the system abstains when no
  retrieved chunk covers the question.

### Tail latency (in-process, 500 requests, 8 concurrent, laptop)

| Setting | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|
| default BLAS threads | 1.5 ms | 16.0 ms | 43.1 ms | 1308 req/s |
| `OMP_NUM_THREADS=1` | 2.5 ms | 12.6 ms | **21.5 ms** | **1944 req/s** |

Per-stage timings showed the tail came almost entirely from **dense search**: the BLAS thread pools competed with
the 8 request threads. Pinning BLAS to one thread **halved p99** and raised throughput by 49%, while p50 got
slightly worse. That trade-off is why you track p95/p99 and not the average. (With a hosted LLM, generation adds
~1–3 s and becomes the main tail; see Q12 in the interview doc.)

## Quick start

```bash
cd 01-enterprise-search-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make data      # generate the sample corpus + QA set
make test      # 11 unit + end-to-end tests
make eval      # experiment grid -> results/experiments.md
make bench     # p50 / p95 / p99 latency
make ask Q="How do I request VPN access?"
make serve     # FastAPI on :8000  ->  POST /ask  {"question": "...", "user_groups": ["eng"]}
```

**Turn on real models:**

```bash
pip install -r requirements-full.txt
export ANTHROPIC_API_KEY=...                       # for Claude answer generation
ESEARCH_EMBEDDER=bge-small ESEARCH_RERANKER=cross-encoder ESEARCH_VECTOR_STORE=faiss \
ESEARCH_GENERATOR=claude make ask Q="Can I deploy on Friday afternoon?"
make eval-full                                     # adds bge-small + cross-encoder to the grid
```

**Use a real benchmark (e.g. an Enterprise RAG benchmark export):** map its fields with
[`data/convert_external.py`](data/convert_external.py), then run `python evals/run_eval.py --data data/bench`.

## Project structure

```text
src/esearch/
  ingest.py       normalize Slack/Jira/Confluence/email -> Document, dedupe, ACL groups
  chunking.py     fixed | recursive | source_aware (+ contextual headers)
  text.py         tokenizer (keeps IDs like OPS-1423 whole) + light stemming
  bm25.py         BM25 written from scratch (inverted index)
  embeddings.py   hashing (offline) | sentence-transformers (BGE), query cache
  vectorstore.py  numpy exact search | FAISS flat / HNSW
  hybrid.py       Reciprocal Rank Fusion
  rerank.py       none | lexical (+ recency prior) | cross-encoder
  generate.py     extractive (offline) | Claude with strict citation prompt
  citations.py    verify markers + support, enforce (drop or refuse)
  pipeline.py     SearchEngine: index -> retrieve -> rerank -> generate -> verify -> retry
  api.py          FastAPI /ask /health /metrics
evals/
  metrics.py      context recall / precision, MRR, nDCG, citation precision, percentiles
  run_eval.py     experiment grid + per-question-type breakdown
  latency_bench.py  concurrent load test, per-stage p50/p95/p99
data/             sample generator + external-dataset converter
tests/            pytest suite (runs in CI on every push)
```

## Resume bullets (copy these, then edit with your real numbers)

- Built a production-style RAG search engine over Slack, Jira, Confluence and email, with **hybrid retrieval**
  (BM25 + dense, Reciprocal Rank Fusion), **cross-encoder reranking** and **per-sentence citation enforcement**
  (verify, retry once, then drop or refuse). Unanswerable and permission-blocked questions were refused 100% of the time.
- Ran a chunking × embedding × retrieval × reranker experiment grid. **Source-aware chunking with contextual
  headers raised answer accuracy from 63% to 97%**, and hybrid + rerank reached **context recall 1.0 / precision 0.95**.
- Profiled tail latency per pipeline stage under concurrent load. Found BLAS thread oversubscription in vector
  search and **halved p99 latency (43 ms → 21 ms) while raising throughput 49%**.
- Enforced **document-level ACLs before generation**, so the LLM never sees text the user isn't allowed to read.
  Shipped as a FastAPI service with Docker, CI and evaluation regression checks on every PR.

## Honest limitations (good to bring up yourself in interviews)

- The sample corpus is synthetic and small, so absolute numbers are optimistic. The value is the **method**:
  labelled eval set, experiment grid, per-type breakdown, tail-latency profiling.
- The citation "support" check is lexical overlap. For production, use an NLI model or an LLM-as-judge for
  faithfulness.
- The index is in memory and rebuilt at startup. For production, use incremental ingestion (CDC / webhooks), a managed
  vector DB, and ACL sync from the source systems.
