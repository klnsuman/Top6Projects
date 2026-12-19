"""Embedding models behind one interface so experiments can swap them.

- HashingEmbedder: zero-download baseline (feature hashing of words + char trigrams).
  Captures spelling variants ("onboard"/"onboarding") but not true synonyms.
- SentenceTransformerEmbedder: real dense model, e.g. BAAI/bge-small-en-v1.5 (384-d).
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import List

import numpy as np

from .text import tokenize


class Embedder:
    dim: int

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def _l2(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _bucket(self, feat: str) -> int:
        return int(hashlib.md5(feat.encode()).hexdigest()[:8], 16) % self.dim

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                out[row, self._bucket("w:" + tok)] += 1.0
                padded = f"#{tok}#"
                for i in range(len(padded) - 2):
                    out[row, self._bucket("c:" + padded[i:i + 3])] += 0.3
        return _l2(np.log1p(out))


class SentenceTransformerEmbedder(Embedder):
    # BGE models are trained with an instruction prefix on the *query* side only.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.prefix = self.QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        # Content-hash cache: re-indexing only pays for chunks whose text changed
        # (same idea as incremental re-embedding in a production ingest job).
        cache = self.__dict__.setdefault("_cache", {})
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            vecs = self.model.encode([texts[i] for i in missing], batch_size=64, normalize_embeddings=True,
                                     convert_to_numpy=True).astype(np.float32)
            cache.update(zip((keys[i] for i in missing), vecs))
        return np.stack([cache[k] for k in keys]) if keys else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._cached_query(text)

    @lru_cache(maxsize=4096)  # repeated questions skip the model entirely -> lower p99
    def _cached_query(self, text: str) -> np.ndarray:
        return self.embed_documents([self.prefix + text])[0]


@lru_cache(maxsize=4)  # one loaded model (and its embedding cache) per name per process
def make_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "bge-small":
        return SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
    return SentenceTransformerEmbedder(name)
