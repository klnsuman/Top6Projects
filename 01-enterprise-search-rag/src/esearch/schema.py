"""Core data types shared by every stage of the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Document:
    """One normalized record from any source (Slack thread, Jira ticket, wiki page, email)."""

    doc_id: str
    source: str                      # "slack" | "jira" | "confluence" | "email"
    title: str
    text: str
    url: str = ""
    author: str = ""
    created_at: str = ""             # ISO-8601
    allowed_groups: List[str] = field(default_factory=lambda: ["all"])  # ACL
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class Chunk:
    """A retrievable unit. Keeps a pointer back to its parent document for citations."""

    chunk_id: str
    doc_id: str
    text: str
    source: str
    title: str
    url: str = ""
    allowed_groups: List[str] = field(default_factory=lambda: ["all"])
    position: int = 0               # index of the chunk inside its document
    created_at: str = ""            # carried from the doc; used to prefer newer info on conflicts


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    retriever: str = ""             # "bm25" | "dense" | "hybrid" | "rerank"


@dataclass
class Citation:
    marker: str                     # e.g. "S1"
    doc_id: str
    chunk_id: str
    title: str
    source: str
    url: str


@dataclass
class Answer:
    question: str
    text: str
    citations: List[Citation]
    contexts: List[ScoredChunk]
    grounded: bool                  # passed citation enforcement?
    timings_ms: Dict[str, float] = field(default_factory=dict)
    refusal_reason: Optional[str] = None
