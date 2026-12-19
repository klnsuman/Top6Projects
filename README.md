# Top 6 Projects: Agentic AI / LLM Engineering Portfolio

Six production-style projects, each with runnable code, architecture diagrams, measured results, and an
interview Q&A that links every answer to the code that implements it.

| # | Project | What it proves | Status |
|---|---|---|---|
| 01 | [Enterprise Search System (Production RAG)](01-enterprise-search-rag/) | Hybrid retrieval, reranking, enforced citations, ACLs, evals (context recall/precision), p95/p99 latency | ✅ Done |
| 01b | [Enterprise Search RAG (2nd approach)](01-enterprise-search-rag-2ndApproach/) | Chunking, Chroma/FAISS, hybrid retrieval, reranking, citations, recall/precision, latency experiments | 🧪 Prototype |
| 02 | [Multi-Step Autonomous Agent with Governance (τ²-bench)](02-tau-bench-agent/) | Claude ReAct loop on airline/retail/telecom, HITL sign-off gates for irreversible actions, OpenTelemetry step tracing, pass^k evals | ✅ Built · live runs pending |
| 03 | [Multi-Agent Clinical Coding (ICD-10-CM, MIMIC-IV)](03-clinical-coding-agents/) | Local-LLM extractor/navigator/critic agents, deterministic FY2027 guideline engine with citations, typed repair loop, auto-finalize vs human-review routing, PhysioNet-compliant local inference | ✅ Built · MIMIC-IV-Note run pending access |
| 04 | _coming next_ | | ⏳ |
| 05 | _coming next_ | | ⏳ |
| 06 | _coming next_ | | ⏳ |

## How each project is laid out

```text
NN-project-name/
  README.md              what it does, results table, quick start, resume bullets
  docs/ARCHITECTURE.md   Mermaid flow diagrams (render directly on GitHub)
  docs/INTERVIEW_QA.md   interview questions -> spoken answer -> link to the exact code lines
  src/                   the implementation
  evals/                 metrics + experiment scripts
  results/               committed experiment outputs
  tests/                 pytest, run in CI
```

## Start here

```bash
cd 01-enterprise-search-rag
pip install -r requirements.txt
make data test eval
make ask Q="What was the root cause of OPS-1423?"
```
