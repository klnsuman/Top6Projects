# Architecture & Project Flow

[← back to project README](../README.md) · [Interview Q&A →](INTERVIEW_QA.md)

## 1. End-to-end system

```mermaid
flowchart TB
    subgraph Sources["Fragmented sources"]
        SL[Slack threads]
        JI[Jira tickets + comments]
        CO[Confluence pages]
        EM[Emails]
    end

    subgraph Ingest["Ingestion · ingest.py"]
        NORM[Source-specific normalizers<br/>to one Document schema]
        DED[Dedupe forwarded / reposted copies]
        ACL[Attach ACL groups per doc]
    end

    subgraph Index["Indexing · chunking.py, bm25.py, embeddings.py, vectorstore.py"]
        CH[Chunker<br/>fixed / recursive / source-aware]
        HDR["Contextual header<br/>[jira] OPS-1423: Checkout API ..."]
        BM[(BM25 inverted index)]
        EMB[Embedder<br/>hashing / BGE-small]
        VS[(Vector store<br/>numpy / FAISS / HNSW)]
    end

    SL & JI & CO & EM --> NORM --> DED --> ACL --> CH --> HDR
    HDR --> BM
    HDR --> EMB --> VS
```

## 2. One request: retrieve → verify → answer

```mermaid
sequenceDiagram
    autonumber
    participant U as Employee
    participant API as FastAPI /ask
    participant R as Retriever (pipeline.py)
    participant RR as Reranker
    participant L as LLM (Claude / extractive)
    participant C as Citation verifier

    U->>API: question + user_groups
    API->>R: retrieve(question, groups)
    par keyword
        R->>R: BM25 top-30 (ACL-filtered)
    and semantic
        R->>R: dense top-30 (ACL-filtered)
    end
    R->>R: Reciprocal Rank Fusion
    R->>RR: 30 candidates
    RR-->>R: top-5 chunks, numbered S1..S5
    R->>L: question + numbered context
    L-->>C: draft answer with [S#] markers
    C->>C: markers valid? sentence supported by cited chunk?
    alt every sentence passes
        C-->>API: answer + citations
    else some fail
        C->>L: retry once with feedback (unsupported sentences, bad markers)
        L-->>C: revised draft
        C->>C: re-check, drop unsupported sentences
        alt nothing grounded left
            C-->>API: "I could not find this in the knowledge base."
        else
            C-->>API: grounded subset + citations
        end
    end
    API-->>U: answer, citations (url/title/source), per-stage timings
```

## 3. Experiment & evaluation loop

```mermaid
flowchart LR
    QA[Labelled QA set<br/>question, gold doc ids, tags] --> GRID
    GRID[Grid: chunker x embedder x<br/>retrieval mode x reranker] --> RUN[Run every question]
    RUN --> M1[Retrieval: context recall,<br/>context precision, MRR, nDCG]
    RUN --> M2[Generation: answer accuracy,<br/>citation precision, refusal accuracy]
    RUN --> M3[Latency: p50 / p95 / p99<br/>per stage]
    M1 & M2 & M3 --> PICK[Pick best config]
    PICK --> SLICE[Slice by question type:<br/>exact_id, paraphrase, conflict, acl, multi_hop]
    SLICE --> FIX[Find weakest slice, fix it,<br/>re-run: CI blocks regressions]
    FIX --> GRID
```

Real example from building this project: the slice table showed `exact_id` answer accuracy at **0.08**. Root cause:
the chunk packer joined lines with spaces, so "Root cause: …" got merged into the Slack/Jira text around it.
Fixing [`_pack`](../src/esearch/chunking.py#L42-L61) to keep line boundaries took it to **1.00**.

## 4. Deployment view

```mermaid
flowchart LR
    LB[Load balancer] --> W1[uvicorn worker 1<br/>in-memory index]
    LB --> W2[uvicorn worker 2<br/>in-memory index]
    W1 & W2 --> LLM[Claude API<br/>fallbacks=default]
    W1 & W2 --> MET["GET /metrics: p50, p95, p99"]
    ING[Ingestion job<br/>webhooks / nightly] -. "rebuild + hot-swap" .-> W1 & W2
```

| Concern | What this repo does | What production would add |
|---|---|---|
| Freshness | rebuilds the index at startup | CDC / webhooks, incremental upserts, tombstones for deletes |
| Scale | numpy exact search | FAISS HNSW / IVF-PQ or a managed vector DB (Qdrant, pgvector, OpenSearch) |
| Security | ACL filter before generation | sync ACLs from source systems, audit log of who saw which doc |
| Latency | per-stage timers, query embedding cache | semantic answer cache, streaming tokens, smaller reranker, autoscaling |
| Quality | lexical support check | NLI / LLM-judge faithfulness, online thumbs-up/down feedback |
