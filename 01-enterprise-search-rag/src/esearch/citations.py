"""Strict citation grounding.

Contract with the generator: every sentence in the answer ends with one or more markers
like [S2] that point at the numbered context chunks. After generation we *verify*:

1. Marker validity   - [S7] when only 5 chunks were given is a hallucinated citation.
2. Coverage          - fraction of sentences that carry at least one valid marker.
3. Support           - the sentence's content words actually appear in the cited chunk(s)
                       (cheap lexical entailment proxy; swap in an NLI model or an
                       LLM-judge for production).

The pipeline then *enforces*: unsupported sentences are dropped, and if nothing grounded
remains the system refuses instead of answering. No citation -> no claim.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Set

from .schema import ScoredChunk
from .text import tokenize

NOT_FOUND = "I could not find this in the knowledge base."
_ANY_MARKER = re.compile(r"\[S[\d,\sS]+\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z0-9\"'(])")


@dataclass
class SentenceCheck:
    sentence: str
    markers: List[int]
    valid: bool
    support: float


@dataclass
class CitationReport:
    sentences: List[SentenceCheck] = field(default_factory=list)
    coverage: float = 0.0
    invalid_markers: Set[int] = field(default_factory=set)
    is_refusal: bool = False

    @property
    def used_markers(self) -> Set[int]:
        return {m for s in self.sentences if s.valid for m in s.markers}


def format_context(chunks: List[ScoredChunk]) -> str:
    return "\n\n".join(
        f"[S{i}] ({c.chunk.source} | {c.chunk.title})\n{c.chunk.text}"
        for i, c in enumerate(chunks, start=1)
    )


def split_sentences(answer: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(answer.strip()) if s.strip()]


def _markers(sentence: str) -> List[int]:
    found = []
    for m in re.finditer(r"\[([^\]]+)\]", sentence):
        found += [int(x) for x in re.findall(r"S?(\d+)", m.group(1)) if m.group(1).lstrip().startswith("S")]
    return found


def check(answer: str, chunks: List[ScoredChunk], min_support: float) -> CitationReport:
    report = CitationReport()
    if NOT_FOUND.lower() in answer.lower():
        report.is_refusal, report.coverage = True, 1.0
        return report
    n = len(chunks)
    for sent in split_sentences(answer):
        marks = _markers(sent)
        bad = {m for m in marks if not 1 <= m <= n}
        report.invalid_markers |= bad
        good = [m for m in marks if 1 <= m <= n]
        claim = set(tokenize(_ANY_MARKER.sub("", sent)))
        evidence = set()
        for m in good:
            evidence |= set(tokenize(chunks[m - 1].chunk.text))
        support = len(claim & evidence) / max(len(claim), 1)
        report.sentences.append(SentenceCheck(sent, good, bool(good) and support >= min_support, support))
    if report.sentences:
        report.coverage = sum(s.valid for s in report.sentences) / len(report.sentences)
    return report


def enforce(answer: str, report: CitationReport, min_coverage: float) -> tuple:
    """Return (final_text, grounded). Drops unsupported sentences; refuses if nothing is left."""
    if report.is_refusal:
        return NOT_FOUND, True
    if report.sentences and report.coverage >= min_coverage:
        return answer.strip(), True
    kept = [s.sentence for s in report.sentences if s.valid]
    if kept:
        return " ".join(kept), True
    return NOT_FOUND, False
