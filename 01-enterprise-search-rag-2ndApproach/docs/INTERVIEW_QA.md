# Interview Q&A

## Why combine keyword and semantic retrieval?

Enterprise queries often contain exact identifiers, acronyms, or ticket IDs where lexical retrieval helps, alongside paraphrases where semantic retrieval helps. The implementation combines the two ranked lists with reciprocal rank fusion in [index.py](../src/enterprise_search/index.py), then can rerank the fused candidates with a CrossEncoder.

## How can chunking affect results?

The project exposes fixed-window, paragraph, and sentence chunking in [chunking.py](../src/enterprise_search/chunking.py). Separate database and vector directories let experiments compare chunking without reusing stale chunks. Chunk size and overlap should be evaluated against the same corpus and question set.

## How are citations enforced?

[qa.py](../src/enterprise_search/qa.py) asks the answer model to cite each sentence using numbered source labels and rejects missing or out-of-range labels. The API maps labels to retrieved evidence in [api.py](../src/enterprise_search/api.py). This is structural validation; semantic support still needs answer-quality evaluation.

## How do you evaluate retrieval?

[evaluation.py](../src/enterprise_search/evaluation.py) compares retrieved document IDs with the benchmark's expected document IDs. It reports document-level context recall and precision for questions with labels, broken down by question type. It also reports steady-state retrieval latency p95 and p99.

## What does the latency number include?

The evaluator times retrieval, including embedding and optional reranking, after a warm-up query. It excludes answer generation. The FastAPI service reports retrieval, generation, and total request time; use a concurrent HTTP load generator for end-to-end tail latency.
