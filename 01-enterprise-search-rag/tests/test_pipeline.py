import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from esearch import SearchEngine, Settings  # noqa: E402
from esearch.bm25 import BM25Index  # noqa: E402
from esearch.chunking import chunk_corpus  # noqa: E402
from esearch.citations import NOT_FOUND, check, enforce  # noqa: E402
from esearch.hybrid import reciprocal_rank_fusion  # noqa: E402
from esearch.ingest import load_corpus  # noqa: E402
from esearch.schema import Chunk, Document, ScoredChunk  # noqa: E402
from evals.metrics import context_precision, context_recall, percentile  # noqa: E402

CORPUS = ROOT / "data/sample/corpus.jsonl"


@pytest.fixture(scope="module")
def docs():
    return load_corpus(CORPUS)


@pytest.fixture(scope="module")
def engine(docs):
    return SearchEngine(Settings()).index(docs)


def _ctx(*texts):
    return [ScoredChunk(Chunk(f"d{i}::0", f"d{i}", t, "confluence", f"T{i}"), 1.0) for i, t in enumerate(texts)]


# ---------- ingestion ----------
def test_dedupe_drops_forwarded_duplicate(docs):
    ids = {d.doc_id for d in docs}
    assert "email-sec-phish" in ids and "email-sec-phish-fwd" not in ids


# ---------- chunking ----------
def test_source_aware_keeps_slack_messages_whole_and_adds_header():
    d = Document("s1", "slack", "#x thread", "a: " + "word " * 50 + "\nb: short reply")
    chunks = chunk_corpus([d], "source_aware", size=30, overlap=0)
    assert all(c.text.startswith("[slack] #x thread") for c in chunks)
    assert any(c.text.endswith("b: short reply") for c in chunks)


def test_fixed_chunks_overlap():
    d = Document("d", "confluence", "t", " ".join(str(i) for i in range(100)))
    chunks = chunk_corpus([d], "fixed", size=40, overlap=10)
    assert chunks[1].text.split()[0] == "30"


# ---------- retrieval ----------
def test_bm25_exact_identifier():
    idx = BM25Index().build(["ticket OPS-1423 latency", "general latency notes", "OPS-999 unrelated"])
    assert idx.search("OPS-1423", 3)[0][0] == 0


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[(1, 9.0), (2, 5.0)], [(2, 0.9), (3, 0.8)]], k=60)
    assert fused[0][0] == 2   # doc 2 is in both lists


def test_acl_blocks_restricted_doc(engine):
    q = "salary band Senior Software Engineer"
    assert "conf-salary-bands" in {c.chunk.doc_id for c in engine.retrieve(q, ["hr"])}
    assert "conf-salary-bands" not in {c.chunk.doc_id for c in engine.retrieve(q, ["eng"])}


# ---------- citations ----------
def test_citation_check_flags_invalid_and_unsupported():
    ctx = _ctx("The VPN port is 51820.")
    rep = check("The VPN port is 51820. [S1] The office has a gym. [S1] Lunch is free. [S9]", ctx, 0.25)
    assert [s.valid for s in rep.sentences] == [True, False, False]
    assert rep.invalid_markers == {9}
    text, grounded = enforce("x", rep, 1.0)
    assert grounded and text == "The VPN port is 51820. [S1]"


def test_enforce_refuses_when_nothing_grounded():
    rep = check("Totally made up claim.", _ctx("unrelated text"), 0.25)
    assert enforce("Totally made up claim.", rep, 1.0) == (NOT_FOUND, False)


# ---------- end to end ----------
def test_answer_cites_gold_doc(engine):
    ans = engine.answer("What port does the VPN gateway use?")
    assert "51820" in ans.text and ans.grounded
    assert "conf-vpn" in {c.doc_id for c in ans.citations}
    assert {"bm25_ms", "dense_ms", "rerank_ms", "generate_ms", "total_ms"} <= set(ans.timings_ms)


# ---------- metrics ----------
def test_metrics():
    assert context_recall(["a", "b"], ["a", "c"]) == 0.5
    assert context_precision(["x", "a"], ["a"]) == 0.5
    assert context_precision(["a", "x"], ["a"]) == 1.0
    assert math.isnan(context_recall(["a"], []))
    assert percentile(list(range(1, 101)), 95) == 95


def test_self_correction_retry_with_fake_llm(docs):
    """Simulates an LLM that hallucinates a citation first, then fixes it after feedback."""
    class FakeLLM:
        def __init__(self):
            self.calls = []

        def generate(self, question, chunks, feedback=None):
            self.calls.append(feedback)
            if feedback is None:
                return "The VPN port is 51820. [S9]"          # invalid marker -> must be rejected
            return "The VPN gateway uses port 51820. [S1]"

    eng = SearchEngine(Settings()).index(docs)
    eng.generator = FakeLLM()
    ans = eng.answer("What port does the VPN gateway use?")
    assert len(eng.generator.calls) == 2 and "invalid markers: [9]" in eng.generator.calls[1]
    assert ans.grounded and ans.citations[0].doc_id == "conf-vpn"
    assert "regenerate_ms" in ans.timings_ms
