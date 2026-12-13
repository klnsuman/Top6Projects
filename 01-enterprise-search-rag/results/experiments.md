# Experiment grid (199 docs, 25 questions, generator=extractive)

| chunker | embedder | mode | reranker | ctx_recall | ctx_precision | MRR | nDCG@5 | answer_kw | cite_prec | refusal_ok | p50_ms | p95_ms | p99_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed | hashing | bm25 | none | 1.000 | 0.949 | 0.949 | 0.962 | 0.629 | 0.794 | 1.000 | 0.080 | 0.130 | 0.220 |
| fixed | hashing | bm25 | lexical | 0.957 | 0.935 | 0.935 | 0.940 | 0.629 | 0.794 | 1.000 | 0.240 | 0.930 | 1.310 |
| fixed | hashing | dense | none | 0.957 | 0.906 | 0.906 | 0.919 | 0.629 | 0.711 | 1.000 | 0.130 | 0.410 | 0.630 |
| fixed | hashing | dense | lexical | 0.957 | 0.906 | 0.906 | 0.919 | 0.629 | 0.750 | 1.000 | 0.400 | 1.310 | 1.960 |
| fixed | hashing | hybrid | none | 0.957 | 0.906 | 0.906 | 0.919 | 0.629 | 0.750 | 1.000 | 0.140 | 0.190 | 0.210 |
| fixed | hashing | hybrid | lexical | 1.000 | 0.920 | 0.920 | 0.940 | 0.629 | 0.750 | 1.000 | 0.390 | 0.470 | 0.510 |
| recursive | hashing | bm25 | none | 1.000 | 0.949 | 0.949 | 0.962 | 0.922 | 0.886 | 1.000 | 0.100 | 0.150 | 0.170 |
| recursive | hashing | bm25 | lexical | 0.957 | 0.935 | 0.935 | 0.940 | 0.922 | 0.886 | 1.000 | 0.230 | 0.460 | 0.460 |
| recursive | hashing | dense | none | 0.957 | 0.906 | 0.906 | 0.919 | 0.922 | 0.886 | 1.000 | 0.140 | 0.190 | 0.190 |
| recursive | hashing | dense | lexical | 0.957 | 0.906 | 0.906 | 0.919 | 0.922 | 0.886 | 1.000 | 0.400 | 0.480 | 0.500 |
| recursive | hashing | hybrid | none | 0.957 | 0.906 | 0.906 | 0.919 | 0.922 | 0.886 | 1.000 | 0.170 | 0.230 | 0.280 |
| recursive | hashing | hybrid | lexical | 1.000 | 0.920 | 0.920 | 0.940 | 0.922 | 0.886 | 1.000 | 0.420 | 0.520 | 0.540 |
| source_aware | hashing | bm25 | none | 1.000 | 0.949 | 0.949 | 0.962 | 0.966 | 0.891 | 1.000 | 0.110 | 0.150 | 0.180 |
| source_aware | hashing | bm25 | lexical | 1.000 | 0.949 | 0.949 | 0.962 | 0.966 | 0.891 | 1.000 | 0.270 | 0.510 | 0.520 |
| source_aware | hashing | dense | none | 0.957 | 0.906 | 0.906 | 0.919 | 0.966 | 0.891 | 1.000 | 0.150 | 0.190 | 0.200 |
| source_aware | hashing | dense | lexical | 1.000 | 0.949 | 0.949 | 0.962 | 0.966 | 0.891 | 1.000 | 0.450 | 0.530 | 0.550 |
| source_aware | hashing | hybrid | none | 1.000 | 0.928 | 0.928 | 0.946 | 0.966 | 0.891 | 1.000 | 0.170 | 0.230 | 0.240 |
| source_aware | hashing | hybrid | lexical | 1.000 | 0.949 | 0.949 | 0.962 | 0.966 | 0.891 | 1.000 | 0.460 | 0.560 | 0.580 |
