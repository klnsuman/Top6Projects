"""Ask a question from the terminal.

    python -m esearch.cli "How do I get VPN access?" --groups eng
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import Settings
from .ingest import load_corpus
from .pipeline import SearchEngine

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "data/sample/corpus.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--groups", nargs="*", default=None, help="caller's ACL groups")
    ap.add_argument("--generator", default=None, help="extractive | claude")
    args = ap.parse_args()

    overrides = {"generator": args.generator} if args.generator else {}
    engine = SearchEngine(Settings.from_env(**overrides)).index(load_corpus(Path(args.corpus)))
    ans = engine.answer(args.question, args.groups)

    print(f"\n{ans.text}\n")
    for c in ans.citations:
        print(f"  [{c.marker}] {c.source:<10} {c.title}  {c.url}")
    print(f"\ngrounded={ans.grounded}  timings={ans.timings_ms}")


if __name__ == "__main__":
    main()
