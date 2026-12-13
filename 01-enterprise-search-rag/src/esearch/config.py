"""Single place for every tunable knob. Override any field with an env var: ESEARCH_<FIELD>."""
from __future__ import annotations

import os
from dataclasses import dataclass, fields


@dataclass
class Settings:
    # chunking: "fixed" | "recursive" | "source_aware"
    chunker: str = "source_aware"
    chunk_size: int = 120            # words
    chunk_overlap: int = 20          # words

    # embeddings: "hashing" (offline, no download) | "bge-small" | any sentence-transformers id
    embedder: str = "hashing"
    # vector store: "numpy" | "faiss"
    vector_store: str = "numpy"

    # retrieval
    retrieval_mode: str = "hybrid"   # "bm25" | "dense" | "hybrid"
    candidate_k: int = 30            # per-retriever candidates fed into fusion
    rrf_k: int = 60                  # RRF damping constant
    reranker: str = "lexical"        # "none" | "lexical" | "cross-encoder"
    top_k: int = 5                   # chunks passed to the LLM

    # generation: "extractive" (offline) | "claude"
    generator: str = "extractive"
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "low"       # RAG answers are short; low effort keeps p95 down

    # citation enforcement
    min_citation_coverage: float = 1.0   # fraction of answer sentences that must carry a valid [S#]
    min_support_overlap: float = 0.25    # lexical overlap between a sentence and its cited chunk

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        s = cls()
        for f in fields(cls):
            env = os.getenv(f"ESEARCH_{f.name.upper()}")
            if env is not None:
                setattr(s, f.name, type(getattr(s, f.name))(env))
        for k, v in overrides.items():
            setattr(s, k, v)
        return s
