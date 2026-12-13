# Retrieval experiments

Run baseline, lexical, semantic, and reranked configurations from this project directory:

```bash
PYTHONPATH=src python -m enterprise_search.cli evaluate --limit 25 --top-k 8 --output data/eval-hybrid.json
PYTHONPATH=src python -m enterprise_search.cli --retrieval-mode keyword evaluate --limit 25 --output data/eval-keyword.json
PYTHONPATH=src python -m enterprise_search.cli --retrieval-mode semantic evaluate --limit 25 --output data/eval-semantic.json
PYTHONPATH=src python -m enterprise_search.cli --reranker-model "your-cross-encoder-model" evaluate --limit 25 --output data/eval-reranked.json
```

Each run uses the same benchmark questions. Keep the indexed corpus, chunking configuration, top-k, embedding model, and vector backend fixed when isolating the effect of a retrieval change. Use `--limit 0` for the full question set. Unlabeled question types are omitted from context recall/precision averages.

No metrics are committed yet. Run the experiment before making quantitative performance claims.
