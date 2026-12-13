"""Three chunking strategies to compare in experiments.

- fixed:        sliding window of N words with overlap. Simple baseline; cuts mid-sentence.
- recursive:    split by paragraph -> sentence -> word, then greedily pack up to N words.
                Respects natural boundaries (same idea as LangChain's RecursiveCharacterTextSplitter).
- source_aware: recursive packing, but each source's natural unit is kept intact
                (one Slack message / one Jira comment never gets split) AND every chunk is
                prefixed with a contextual header "[source] title". The header is the trick
                that lets a chunk like "Approved, go ahead." still match "VPN rollout approval".
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List

from .schema import Chunk, Document

_SENT = re.compile(r"(?<=[.!?])\s+")


def _words(text: str) -> List[str]:
    return text.split()


def _make(doc: Document, pieces: List[str], header: bool) -> List[Chunk]:
    prefix = f"[{doc.source}] {doc.title}\n" if header else ""
    return [
        Chunk(chunk_id=f"{doc.doc_id}::{i}", doc_id=doc.doc_id, text=prefix + p.strip(),
              source=doc.source, title=doc.title, url=doc.url,
              allowed_groups=list(doc.allowed_groups), position=i, created_at=doc.created_at)
        for i, p in enumerate(pieces) if p.strip()
    ]


def fixed_chunks(doc: Document, size: int, overlap: int) -> List[Chunk]:
    w = _words(doc.text)
    step = max(1, size - overlap)
    pieces = [" ".join(w[i:i + size]) for i in range(0, max(len(w), 1), step)]
    return _make(doc, pieces, header=False)


def _pack(units: List[str], size: int, overlap: int) -> List[str]:
    """Greedy packing of atomic units into chunks of ~size words, carrying `overlap` words forward.
    Units are joined with newlines so message / field boundaries survive inside the chunk."""
    out, cur, n = [], [], 0
    for u in units:
        uw = _words(u)
        if cur and n + len(uw) > size:
            out.append("\n".join(cur))
            tail = _words(" ".join(cur))[-overlap:] if overlap else []
            cur, n = ([" ".join(tail)] if tail else []), len(tail)
        if len(uw) > size:                       # a single unit bigger than a chunk: hard split
            out.extend(" ".join(uw[i:i + size]) for i in range(0, len(uw), size))
            cur, n = [], 0
            continue
        cur.append(u.strip())
        n += len(uw)
    if cur:
        out.append("\n".join(cur))
    return out


def _recursive_units(text: str) -> List[str]:
    units = []
    for para in re.split(r"\n\s*\n", text):
        units.extend(s for s in _SENT.split(para) if s.strip())
    return units


def recursive_chunks(doc: Document, size: int, overlap: int) -> List[Chunk]:
    return _make(doc, _pack(_recursive_units(doc.text), size, overlap), header=False)


def source_aware_chunks(doc: Document, size: int, overlap: int) -> List[Chunk]:
    if doc.source in ("slack", "jira"):
        units = [ln for ln in doc.text.split("\n") if ln.strip()]   # one message / field / comment
    else:
        units = _recursive_units(doc.text)
    return _make(doc, _pack(units, size, overlap), header=True)


CHUNKERS: Dict[str, Callable[[Document, int, int], List[Chunk]]] = {
    "fixed": fixed_chunks,
    "recursive": recursive_chunks,
    "source_aware": source_aware_chunks,
}


def chunk_corpus(docs: List[Document], strategy: str, size: int, overlap: int) -> List[Chunk]:
    fn = CHUNKERS[strategy]
    return [c for d in docs for c in fn(d, size, overlap)]
