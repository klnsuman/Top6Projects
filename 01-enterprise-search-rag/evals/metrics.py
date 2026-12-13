"""Retrieval, grounding and latency metrics.

All retrieval metrics work at the *document* level: a chunk counts as relevant if its
parent doc is in the question's gold set. (Chunk-level labels are rare in enterprise data.)
These are the deterministic, label-based versions of RAGAS' context recall / precision;
RAGAS' LLM-judged variants estimate the same thing when you have no gold labels.
"""
from __future__ import annotations

import math
from typing import List, Sequence


def dedupe_keep_order(ids: Sequence[str]) -> List[str]:
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def context_recall(retrieved_doc_ids: Sequence[str], gold: Sequence[str]) -> float:
    """Of all the evidence we NEEDED, what fraction did we retrieve?  |gold ∩ retrieved| / |gold|"""
    if not gold:
        return float("nan")
    return len(set(gold) & set(retrieved_doc_ids)) / len(set(gold))


def context_precision(retrieved_doc_ids: Sequence[str], gold: Sequence[str]) -> float:
    """Rank-aware precision (RAGAS definition = average precision over relevant positions):

        CP@K = sum_k ( precision@k * rel_k ) / (# relevant items in top K)

    Rewards putting relevant chunks FIRST — the LLM attends most to the top of the context,
    and irrelevant chunks up top are what cause confident wrong answers."""
    if not gold:
        return float("nan")
    g, hits, total = set(gold), 0, 0.0
    for k, d in enumerate(retrieved_doc_ids, start=1):
        if d in g:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def mrr(retrieved_doc_ids: Sequence[str], gold: Sequence[str]) -> float:
    for k, d in enumerate(retrieved_doc_ids, start=1):
        if d in set(gold):
            return 1.0 / k
    return 0.0


def ndcg(retrieved_doc_ids: Sequence[str], gold: Sequence[str], k: int = 5) -> float:
    g = set(gold)
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(retrieved_doc_ids[:k]) if d in g)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(g), k)))
    return dcg / ideal if ideal else float("nan")


def keyword_answer_score(answer: str, expected_keywords: str) -> float:
    """Cheap answer-correctness proxy: fraction of expected key terms present in the answer."""
    kws = [w.lower().strip(",.") for w in expected_keywords.split() if w]
    if not kws:
        return float("nan")
    a = answer.lower()
    return sum(k in a for k in kws) / len(kws)


def citation_precision(cited_doc_ids: Sequence[str], gold: Sequence[str]) -> float:
    """Of the docs the answer CITED, how many are real evidence? Catches 'citation padding'."""
    if not cited_doc_ids or not gold:
        return float("nan")
    return len(set(cited_doc_ids) & set(gold)) / len(set(cited_doc_ids))


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile. p95 = 95% of requests were at least this fast."""
    if not values:
        return float("nan")
    s = sorted(values)
    idx = max(0, math.ceil(p / 100 * len(s)) - 1)
    return round(s[idx], 2)


def nanmean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")
