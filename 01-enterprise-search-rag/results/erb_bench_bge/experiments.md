# Experiment grid (11309 docs, 150 questions, generator=extractive)

| chunker | embedder | mode | reranker | ctx_recall | ctx_precision | MRR | nDCG@5 | answer_kw | cite_prec | refusal_ok | p50_ms | p95_ms | p99_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recursive | bge-small | dense | none | 0.555 | 0.520 | 0.526 | 0.509 | 0.254 | 0.701 | 0.650 | 22.100 | 121.480 | 220.420 |
| recursive | bge-small | dense | lexical | 0.597 | 0.596 | 0.601 | 0.575 | 0.293 | 0.630 | 0.450 | 7.670 | 8.660 | 9.380 |
| recursive | bge-small | hybrid | none | 0.686 | 0.634 | 0.642 | 0.631 | 0.306 | 0.648 | 0.350 | 118.250 | 219.620 | 244.340 |
| recursive | bge-small | hybrid | lexical | 0.680 | 0.642 | 0.649 | 0.634 | 0.320 | 0.622 | 0.350 | 95.050 | 175.570 | 220.110 |
| source_aware | bge-small | dense | none | 0.609 | 0.571 | 0.575 | 0.555 | 0.298 | 0.736 | 0.500 | 4.790 | 10.840 | 16.860 |
| source_aware | bge-small | dense | lexical | 0.648 | 0.664 | 0.666 | 0.632 | 0.311 | 0.706 | 0.250 | 5.800 | 6.430 | 6.550 |
| source_aware | bge-small | hybrid | none | 0.694 | 0.691 | 0.691 | 0.664 | 0.326 | 0.651 | 0.200 | 77.720 | 129.690 | 153.780 |
| source_aware | bge-small | hybrid | lexical | 0.718 | 0.701 | 0.700 | 0.677 | 0.317 | 0.644 | 0.200 | 78.260 | 131.310 | 155.820 |
