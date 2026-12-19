"""Vector storage. Embeddings are L2-normalized, so inner product == cosine similarity.

- NumpyStore: exact brute-force search. Fine up to ~1M vectors on one box; zero deps.
- FaissStore: same API backed by FAISS. Swap IndexFlatIP for IndexHNSWFlat / IVF-PQ when
  the corpus outgrows memory or exact search gets too slow (trade a little recall for speed).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


class NumpyStore:
    def __init__(self):
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        self.matrix = vectors if self.matrix.size == 0 else np.vstack([self.matrix, vectors])

    def search(self, query: np.ndarray, k: int) -> List[Tuple[int, float]]:
        # numpy 2.0 + macOS Accelerate raises spurious FP warnings on large matmuls (output is fine).
        with np.errstate(all="ignore"):
            sims = self.matrix @ query
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]          # O(n) partial sort, then sort only k
        top = top[np.argsort(-sims[top])]
        return [(int(i), float(sims[i])) for i in top]


class FaissStore:
    def __init__(self, dim: int, hnsw: bool = False):
        import faiss  # optional dependency
        self.index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT) if hnsw \
            else faiss.IndexFlatIP(dim)

    def add(self, vectors: np.ndarray) -> None:
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, query: np.ndarray, k: int) -> List[Tuple[int, float]]:
        scores, ids = self.index.search(query.reshape(1, -1).astype(np.float32), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


def make_store(name: str, dim: int):
    if name == "faiss":
        return FaissStore(dim)
    if name == "faiss-hnsw":
        return FaissStore(dim, hnsw=True)
    return NumpyStore()
