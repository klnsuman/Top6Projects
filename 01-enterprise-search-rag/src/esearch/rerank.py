"""Second-stage re-ranking of the fused candidate list.

Retrieval (bi-encoder / BM25) encodes query and chunk *separately* -> fast but shallow.
A cross-encoder reads (query, chunk) *together* through one transformer -> much better
relevance judgement, but O(candidates) model calls. So: retrieve ~30 cheaply, rerank to 5.
"""
from __future__ import annotations

from typing import List

from .schema import ScoredChunk
from .text import tokenize


class NoopReranker:
    def rerank(self, query: str, cands: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        return cands[:top_k]


class LexicalReranker:
    """Offline stand-in for a cross-encoder: query-term coverage + bigram proximity,
    blended with the fusion score so we never throw away the retriever's signal,
    plus a small recency prior so a 2025 policy email beats the stale 2024 wiki page."""

    def __init__(self, alpha: float = 0.5, recency_weight: float = 0.1):
        self.alpha, self.recency_weight = alpha, recency_weight

    def rerank(self, query: str, cands: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        if not cands:
            return []
        q = tokenize(query)
        qset, qbigrams = set(q), set(zip(q, q[1:]))
        max_fused = max(c.score for c in cands) or 1.0
        dates = sorted({c.chunk.created_at for c in cands})
        recency = {d: i / max(len(dates) - 1, 1) for i, d in enumerate(dates)}   # ISO dates sort lexically
        rescored = []
        for c in cands:
            t = tokenize(c.chunk.text)
            coverage = len(qset & set(t)) / max(len(qset), 1)
            bigram = len(qbigrams & set(zip(t, t[1:]))) / max(len(qbigrams), 1)
            lexical = 0.7 * coverage + 0.3 * bigram
            score = (self.alpha * (c.score / max_fused) + (1 - self.alpha) * lexical
                     + self.recency_weight * lexical * recency[c.chunk.created_at])  # recency only helps relevant chunks
            rescored.append(ScoredChunk(c.chunk, score, "rerank"))
        return sorted(rescored, key=lambda s: -s.score)[:top_k]


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder  # optional dependency
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, cands: List[ScoredChunk], top_k: int) -> List[ScoredChunk]:
        if not cands:
            return []
        scores = self.model.predict([(query, c.chunk.text) for c in cands], batch_size=32)
        ranked = sorted(zip(cands, scores), key=lambda x: -x[1])[:top_k]
        return [ScoredChunk(c.chunk, float(s), "rerank") for c, s in ranked]


def make_reranker(name: str):
    return {"none": NoopReranker, "lexical": LexicalReranker,
            "cross-encoder": CrossEncoderReranker}[name]()
