"""Chunking strategies used by the retrieval experiments."""

from __future__ import annotations

import re


def chunk_text(text: str, strategy: str = "window", size: int = 1_000, overlap: int = 150) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if size < 100 or overlap < 0 or overlap >= size:
        raise ValueError("size must be >= 100 and overlap must be between 0 and size")
    if strategy == "window":
        chunks = []
        for start in range(0, len(text), size - overlap):
            chunks.append(text[start : start + size])
            if start + size >= len(text):
                break
        return chunks
    if strategy == "paragraph":
        blocks = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        chunks: list[str] = []
        current = ""
        for block in blocks:
            if len(block) > size:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(chunk_text(block, "window", size, overlap))
                continue
            candidate = f"{current}\n\n{block}" if current else block
            if len(candidate) > size and current:
                chunks.append(current)
                current = block
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks
    if strategy == "sentence":
        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks = []
        current = ""
        for sentence in sentences:
            if len(sentence) > size:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(chunk_text(sentence, "window", size, overlap))
                continue
            candidate = f"{current} {sentence}" if current else sentence
            if len(candidate) > size and current:
                chunks.append(current)
                current = sentence
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks
    raise ValueError(f"Unknown chunking strategy: {strategy}")
