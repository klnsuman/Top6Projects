# Architecture

This second approach uses a deliberately small local stack so retrieval experiments are easy to reproduce.

```mermaid
flowchart LR
    D[EnterpriseRAG-Bench documents] --> C[Chunking: window / paragraph / sentence]
    C --> F[SQLite FTS5]
    C --> E[Sentence Transformer embeddings]
    E --> V[Chroma or FAISS]
    Q[Question] --> K[Keyword retrieval]
    Q --> S[Semantic retrieval]
    F --> K
    V --> S
    K --> R[Reciprocal Rank Fusion]
    S --> R
    R --> X[Optional CrossEncoder reranker]
    X --> G[Answer model with evidence only]
    G --> Z[Citation format and ID validation]
    Z --> A[Answer + source metadata]
    Q --> M[Benchmark evaluation]
    K --> M
    S --> M
    X --> M
    M --> O[Context recall / precision + retrieval p95/p99]
```

## Grounding and trust boundaries

- The answer model receives retrieved excerpts and source labels, not benchmark gold answers or expected document IDs.
- Source labels map to document IDs, source systems, titles, and retrieved chunk IDs in the response.
- The response is rejected if it contains missing, malformed, or unknown source labels. This validates citation references, not semantic entailment.
- Retrieved benchmark text is untrusted input. The answer prompt tells the model to ignore instructions inside it.
- The benchmark uses synthetic enterprise data. A real deployment must apply identity and access filters before retrieval and preserve them through caching and citations.
