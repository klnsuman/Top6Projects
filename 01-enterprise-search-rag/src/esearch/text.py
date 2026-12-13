"""Tokenization shared by BM25, the lexical reranker and the citation support check."""
from __future__ import annotations

import re
from typing import List

STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or our that the this "
    "to was we were what when where which who why will with you your do does did can should "
    "get many much me my".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def stem(t: str) -> str:
    """Tiny suffix stripper so 'hotfixes'/'hotfix' and 'deploys'/'deploy' match.
    Applied identically to queries and documents, so over-stemming is harmless."""
    if len(t) <= 4 or not t.isalpha():
        return t
    if t.endswith("ies"):
        return t[:-3] + "y"
    for suf in ("ing", "ed", "es", "s"):
        if t.endswith(suf) and not t.endswith("ss"):
            return t[: -len(suf)]
    return t


def tokenize(text: str) -> List[str]:
    """Lowercase, keep identifiers like 'ops-1423' or 'v2.3' intact, drop stopwords, light-stem."""
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]
