"""Fuse keyword (BM25) and semantic (dense) result lists.

Why Reciprocal Rank Fusion (RRF) instead of adding scores?
BM25 scores are unbounded (0..30+), cosine scores live in [-1, 1]. Adding them needs
per-query normalization that is fragile. RRF only uses *ranks*:

    rrf(d) = sum over lists L of 1 / (k + rank_L(d))

so it is scale-free, has one knob (k, default 60), and rewards documents that BOTH
retrievers like. That is exactly what we want for enterprise data: BM25 nails exact
tokens ("OPS-1423", "SAML", error codes), dense nails paraphrases ("how do I get a laptop").
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple


def reciprocal_rank_fusion(result_lists: Sequence[List[Tuple[int, float]]], k: int = 60,
                           weights: Sequence[float] = ()) -> List[Tuple[int, float]]:
    fused: Dict[int, float] = defaultdict(float)
    for li, results in enumerate(result_lists):
        w = weights[li] if weights else 1.0
        for rank, (idx, _score) in enumerate(results, start=1):
            fused[idx] += w / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])
