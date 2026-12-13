"""The search engine: index once, then retrieve -> fuse -> rerank -> generate -> verify.

    question
       |  ACL filter (user groups)
       +--> BM25 top-N  --+
       |                  +--> RRF fusion --> rerank top-K --> LLM --> citation check --> answer
       +--> dense top-N --+                                     ^             |
                                                                +-- retry ----+ (once, with feedback)
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional

from .bm25 import BM25Index
from .chunking import chunk_corpus
from .citations import check, enforce
from .config import Settings
from .embeddings import make_embedder
from .generate import make_generator
from .hybrid import reciprocal_rank_fusion
from .rerank import make_reranker
from .schema import Answer, Chunk, Citation, Document, ScoredChunk
from .vectorstore import make_store


@contextmanager
def _timer(timings: Dict[str, float], name: str):
    t0 = time.perf_counter()
    yield
    timings[name] = round((time.perf_counter() - t0) * 1000, 2)


class SearchEngine:
    def __init__(self, settings: Optional[Settings] = None):
        self.s = settings or Settings()
        self.chunks: List[Chunk] = []
        self.embedder = make_embedder(self.s.embedder)
        self.reranker = make_reranker(self.s.reranker)
        self.generator = make_generator(self.s.generator, self.s.claude_model, self.s.claude_effort)
        self.bm25: Optional[BM25Index] = None
        self.store = None

    # ---------- indexing ----------
    def index(self, docs: List[Document]) -> "SearchEngine":
        self.chunks = chunk_corpus(docs, self.s.chunker, self.s.chunk_size, self.s.chunk_overlap)
        texts = [c.text for c in self.chunks]
        self.bm25 = BM25Index().build(texts)
        vectors = self.embedder.embed_documents(texts)
        self.store = make_store(self.s.vector_store, vectors.shape[1])
        self.store.add(vectors)
        return self

    # ---------- retrieval ----------
    def _allowed(self, idx: int, groups: Optional[Iterable[str]]) -> bool:
        if groups is None:
            return True
        allowed = set(self.chunks[idx].allowed_groups)
        return "all" in allowed or bool(allowed & set(groups))

    def retrieve(self, query: str, user_groups: Optional[Iterable[str]] = None,
                 timings: Optional[Dict[str, float]] = None) -> List[ScoredChunk]:
        t = timings if timings is not None else {}
        n = self.s.candidate_k
        # Over-fetch so ACL filtering doesn't starve the candidate list. Filtering happens
        # BEFORE the LLM ever sees text: a user must never get an answer built from a doc they can't open.
        over = n * 3 if user_groups is not None else n
        lists = []
        if self.s.retrieval_mode in ("bm25", "hybrid"):
            with _timer(t, "bm25_ms"):
                lists.append([r for r in self.bm25.search(query, over) if self._allowed(r[0], user_groups)][:n])
        if self.s.retrieval_mode in ("dense", "hybrid"):
            with _timer(t, "dense_ms"):
                qv = self.embedder.embed_query(query)
                lists.append([r for r in self.store.search(qv, over) if self._allowed(r[0], user_groups)][:n])
        with _timer(t, "fusion_ms"):
            fused = reciprocal_rank_fusion(lists, k=self.s.rrf_k) if len(lists) > 1 else lists[0]
            cands = [ScoredChunk(self.chunks[i], s, self.s.retrieval_mode) for i, s in fused[:n]]
        with _timer(t, "rerank_ms"):
            return self.reranker.rerank(query, cands, self.s.top_k)

    # ---------- answering ----------
    def answer(self, question: str, user_groups: Optional[Iterable[str]] = None) -> Answer:
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        ctx = self.retrieve(question, user_groups, timings)

        with _timer(timings, "generate_ms"):
            draft = self.generator.generate(question, ctx)
        report = check(draft, ctx, self.s.min_support_overlap)
        if not report.is_refusal and report.coverage < self.s.min_citation_coverage:
            feedback = "\n".join(f"- unsupported: {s.sentence}" for s in report.sentences if not s.valid)
            if report.invalid_markers:
                feedback += f"\n- invalid markers: {sorted(report.invalid_markers)}"
            with _timer(timings, "regenerate_ms"):
                draft = self.generator.generate(question, ctx, feedback=feedback)
            report = check(draft, ctx, self.s.min_support_overlap)
        text, grounded = enforce(draft, report, self.s.min_citation_coverage)
        if text != draft.strip():
            report = check(text, ctx, self.s.min_support_overlap)

        citations = [
            Citation(f"S{m}", ctx[m - 1].chunk.doc_id, ctx[m - 1].chunk.chunk_id,
                     ctx[m - 1].chunk.title, ctx[m - 1].chunk.source, ctx[m - 1].chunk.url)
            for m in sorted(report.used_markers)
        ]
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return Answer(question, text, citations, ctx, grounded, timings,
                      None if grounded else "no sentence passed citation verification")
