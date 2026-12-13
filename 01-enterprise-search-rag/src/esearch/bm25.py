"""BM25 (Okapi) keyword retrieval, implemented from scratch so every line is explainable.

score(q, d) = sum over query terms t of
    IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from .text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)  # term -> [(doc_idx, tf)]
        self.doc_len: List[int] = []
        self.idf: Dict[str, float] = {}
        self.avgdl = 0.0

    def build(self, texts: List[str]) -> "BM25Index":
        for i, text in enumerate(texts):
            tf = Counter(tokenize(text))
            self.doc_len.append(sum(tf.values()))
            for term, n in tf.items():
                self.postings[term].append((i, n))
        n_docs = len(texts)
        self.avgdl = sum(self.doc_len) / max(n_docs, 1)
        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        return self

    def search(self, query: str, k: int) -> List[Tuple[int, float]]:
        # Inverted index: only touch documents that contain at least one query term.
        scores: Dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]
