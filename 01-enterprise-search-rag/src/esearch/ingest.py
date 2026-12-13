"""Load fragmented sources and normalize them into one Document schema.

Every source has its own shape (Slack = threads of messages, Jira = fields + comments,
Confluence = pages with headings, Email = headers + body). Normalizing up front means
chunking, indexing and citation code never has to care where text came from.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

from .schema import Document


def _slack(r: Dict) -> Document:
    lines = [f"{m['user']}: {m['text']}" for m in r["messages"]]
    return Document(
        doc_id=r["id"], source="slack", title=f"#{r['channel']} thread",
        text="\n".join(lines), url=r.get("url", ""), author=r["messages"][0]["user"],
        created_at=r.get("ts", ""), allowed_groups=r.get("allowed_groups", ["all"]),
        metadata={"channel": r["channel"]},
    )


def _jira(r: Dict) -> Document:
    parts = [f"Summary: {r['summary']}", f"Status: {r.get('status', '')}",
             f"Description: {r.get('description', '')}"]
    parts += [f"Comment ({c['author']}): {c['body']}" for c in r.get("comments", [])]
    return Document(
        doc_id=r["id"], source="jira", title=f"{r['key']}: {r['summary']}",
        text="\n".join(parts), url=r.get("url", ""), author=r.get("reporter", ""),
        created_at=r.get("created", ""), allowed_groups=r.get("allowed_groups", ["all"]),
        metadata={"key": r["key"], "status": r.get("status", "")},
    )


def _confluence(r: Dict) -> Document:
    return Document(
        doc_id=r["id"], source="confluence", title=r["title"], text=r["body"],
        url=r.get("url", ""), author=r.get("author", ""), created_at=r.get("updated", ""),
        allowed_groups=r.get("allowed_groups", ["all"]), metadata={"space": r.get("space", "")},
    )


def _email(r: Dict) -> Document:
    text = f"From: {r['from']}\nTo: {', '.join(r['to'])}\nSubject: {r['subject']}\n\n{r['body']}"
    return Document(
        doc_id=r["id"], source="email", title=r["subject"], text=text, url=r.get("url", ""),
        author=r["from"], created_at=r.get("date", ""),
        allowed_groups=r.get("allowed_groups", ["all"]),
    )


NORMALIZERS = {"slack": _slack, "jira": _jira, "confluence": _confluence, "email": _email}


def normalize(record: Dict) -> Document:
    """Route a raw record to its source-specific normalizer. Unknown sources must already be
    in Document shape (doc_id/source/title/text) — that's how external benchmarks plug in."""
    fn = NORMALIZERS.get(record.get("source", ""))
    if fn:
        return fn(record)
    return Document(**{k: v for k, v in record.items() if k in Document.__dataclass_fields__})


def load_corpus(path: Path) -> List[Document]:
    docs = [normalize(json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]
    return dedupe(docs)


def dedupe(docs: Iterable[Document]) -> List[Document]:
    """Drop exact-duplicate bodies (forwarded emails, re-posted Slack messages)."""
    seen, out = set(), []
    for d in docs:
        key = hash(" ".join(d.text.lower().split()))
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def load_qa(path: Path) -> List[Dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
