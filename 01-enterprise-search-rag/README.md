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
  hashing embedder, plain BM25 is already strong. (On the real benchmark below, a real embedder still added little.)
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

## Results on EnterpriseRAG-Bench (real benchmark, Confluence + Jira subset)

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) (Onyx, 2026) simulates one company's
internal data: ~512k documents across 9 tools and 500 questions with gold documents. We ran on an **official subset**:

- **11,309 real benchmark documents**: every Confluence and Jira doc from release v1.0.0 (~2% of the corpus).
- **150 official questions**: the 130 whose gold docs are all in Confluence/Jira, plus the 20 "info not found"
  questions. Question IDs and gold doc IDs are unchanged.
- Retrieval metrics are exact against the official gold docs. Answer quality uses our keyword metric, **not** the
  benchmark's GPT-5.4 judge. Use [`evals/export_erb_answers.py`](evals/export_erb_answers.py) to produce the
  official submission file.

Top-k = 5 chunks. Full grids: [hashing embedder](results/erb_bench/experiments.md) ·
[BGE-small embedder](results/erb_bench_bge/experiments.md).

| Chunker | Embedder | Retrieval | Reranker | Context recall | Context precision | Semantic-question recall | p95 |
|---|---|---|---|---|---|---|---|
| source-aware | hashing | dense | none | 0.659 | 0.613 | – | 10 ms |
| source-aware | BGE-small | dense | none | 0.609 | 0.571 | – | 11 ms |
| recursive | hashing | **BM25** | lexical | 0.712 | 0.670 | 0.474 | 120 ms |
| **source-aware** | **BGE-small** | **hybrid** | **lexical** | **0.718** | **0.701** | **0.500** | 131 ms |

**What the real benchmark showed (different from the synthetic set)**
- **Keyword search beats vector search on enterprise data.** BM25 alone (0.71) beat dense-only retrieval with
  either embedder (0.61–0.66). Internal jargon, ticket IDs and project codenames are exact strings, and
  general-purpose embedders don't know them. The leaderboard's own baselines show the same thing on our questions:
  BM25 0.756 vs `text-embedding-3-large` 0.649.
- **A real embedder helped less than expected.** Switching hashing → BGE-small moved semantic-question recall only
  0.47 → 0.50, and the best hybrid gained just +0.006 recall over BM25 alone. The embedder is not the bottleneck.
- **The lexical reranker barely helps when BM25 is already in the mix**, because both reward word overlap.
  Next step: a cross-encoder reranker, which scores meaning (implemented, not yet benchmarked).
- **The weak spots are multi-document questions** ("completeness" 0.37, "project related" 0.38 recall) and
  **refusing on info-not-found** (0.20–0.35). Both point to the same fix: an agentic loop that rewrites the
  query, searches more than once and checks whether it has enough evidence before answering.
- **Latency:** our pure-Python BM25 is the slowest stage at 11k docs (~70 ms per query vs ~5 ms for vector search).
  At full 512k-doc scale it would need a real inverted-index engine (Tantivy, Elasticsearch, OpenSearch).
- **Embedding cache:** BGE embedding of ~100k chunks took ~60 min on an M-series GPU. A content-hash cache cut
  re-indexing for the next configs to ~15 s, the same idea as incremental re-embedding in production.

### Compared with leaderboard systems on the same 130 questions

The leaderboard publishes every system's answers, including retrieved doc IDs, so
[`evals/compare_leaderboard.py`](evals/compare_leaderboard.py) scores their document recall on exactly our questions
([full table](results/erb_bench/leaderboard_comparison.md)).

| System | Doc recall | Semantic recall | Docs returned |
|---|---|---|---|
| codos (#1 on leaderboard, agentic) | 0.977 | 1.000 | 2.4 |
| Mixedbread (+ Opus 5) | 0.955 | 0.921 | 1.9 |
| Minimal RAG | 0.890 | 0.763 | 2.0 |
| BM25 + GPT-5.4 (leaderboard baseline) | 0.756 | 0.526 | 10.0 |
| **This project (best config)** | **0.718** | **0.500** | **≤ 5** |
| Azure AI Search | 0.688 | 0.500 | 3.9 |
| Vector `text-embedding-3-large` (leaderboard baseline) | 0.649 | 0.500 | 10.0 |
| LangChain (default configs) | 0.600 | 0.526 | 3.4 |

> **Not an apples-to-apples ranking.** Leaderboard systems searched the full ~512k-doc corpus; we searched an
> 11k-doc subset, which is easier. Fair summary: *on a source subset, comparable to the BM25 baseline with half
> the documents returned; the top agentic systems are ~25 recall points ahead.*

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

**Run on EnterpriseRAG-Bench (Confluence + Jira subset, ~40 MB download):**

```bash
mkdir -p data/bench_raw && cd data/bench_raw
gh release download v1.0.0 -R onyx-dot-app/EnterpriseRAG-Bench \
    -p 'confluence_slice_*.zip' -p 'jira_slice_*.zip' -p questions.jsonl
for z in *.zip; do unzip -q -o "$z" -d "${z%.zip}"; done && cd ../..
python data/convert_erb.py data/bench_raw data/bench --sources confluence jira
python evals/run_eval.py --data data/bench --out results/erb_bench --repeat 1
python evals/compare_leaderboard.py   # after downloading answers_*.jsonl from the leaderboard Space
```

Other benchmarks in JSONL form: map their fields with [`data/convert_external.py`](data/convert_external.py).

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
  compare_leaderboard.py  score published leaderboard systems on our question set
  export_erb_answers.py   write answers in EnterpriseRAG-Bench's official submission format
data/             sample generator, EnterpriseRAG-Bench converter, generic converter
tests/            pytest suite (runs in CI on every push)
```

## Resume bullets (copy these, then edit with your real numbers)

- Built a production-style RAG search engine over Slack, Jira, Confluence and email, with **hybrid retrieval**
  (BM25 + dense, Reciprocal Rank Fusion), a pluggable **reranking stage** and **per-sentence citation enforcement**
  (verify, retry once, then drop or refuse). Unanswerable and permission-blocked questions were refused 100% of the time.
- Ran a chunking × embedding × retrieval × reranker experiment grid. **Source-aware chunking with contextual
  headers raised answer accuracy from 63% to 97%**, and hybrid + rerank reached **context recall 1.0 / precision 0.95**.
- Evaluated on the **EnterpriseRAG-Bench** Confluence + Jira subset (11k docs, 130 official questions): **context
  recall 0.72 at top-5**. Scored 12 leaderboard systems' published answers on the same questions for a head-to-head
  comparison, and showed BM25 beats dense retrieval on internal jargon (0.71 vs 0.61–0.66).
- Profiled tail latency per pipeline stage under concurrent load. Found BLAS thread oversubscription in vector
  search and **halved p99 latency (43 ms → 21 ms) while raising throughput 49%**.
- Enforced **document-level ACLs before generation**, so the LLM never sees text the user isn't allowed to read.
  Shipped as a FastAPI service with Docker, CI and evaluation regression checks on every PR.

## Honest limitations (good to bring up yourself in interviews)

- The sample corpus is synthetic and small, so its numbers are optimistic. The real-benchmark numbers come from a
  ~2% source subset (easier than the full corpus) and use a keyword answer metric, not the official LLM judge.
- The cross-encoder reranker and Claude generator are implemented but not yet run on the benchmark.
- The citation "support" check is lexical overlap. For production, use an NLI model or an LLM-as-judge for
  faithfulness.
- The index is in memory and rebuilt at startup. For production, use incremental ingestion (CDC / webhooks), a managed
  vector DB, and ACL sync from the source systems.
