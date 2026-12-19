# Experiment grid (11309 docs, 150 questions, generator=extractive)

| chunker | embedder | mode | reranker | ctx_recall | ctx_precision | MRR | nDCG@5 | answer_kw | cite_prec | refusal_ok | p50_ms | p95_ms | p99_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed | hashing | bm25 | none | 0.677 | 0.673 | 0.681 | 0.649 | 0.372 | 0.608 | 0.300 | 66.840 | 112.330 | 136.770 |
| fixed | hashing | bm25 | lexical | 0.696 | 0.661 | 0.669 | 0.647 | 0.371 | 0.595 | 0.300 | 66.910 | 115.240 | 133.640 |
| fixed | hashing | dense | none | 0.579 | 0.557 | 0.565 | 0.541 | 0.344 | 0.606 | 0.450 | 8.370 | 8.880 | 9.180 |
| fixed | hashing | dense | lexical | 0.650 | 0.616 | 0.628 | 0.609 | 0.365 | 0.579 | 0.350 | 10.260 | 11.180 | 14.280 |
| fixed | hashing | hybrid | none | 0.673 | 0.650 | 0.657 | 0.636 | 0.363 | 0.619 | 0.350 | 79.550 | 126.790 | 146.390 |
| fixed | hashing | hybrid | lexical | 0.673 | 0.637 | 0.644 | 0.629 | 0.367 | 0.596 | 0.350 | 82.490 | 129.600 | 160.030 |
| recursive | hashing | bm25 | none | 0.706 | 0.685 | 0.694 | 0.668 | 0.303 | 0.630 | 0.350 | 74.640 | 124.750 | 148.890 |
| recursive | hashing | bm25 | lexical | 0.712 | 0.670 | 0.677 | 0.657 | 0.308 | 0.624 | 0.350 | 72.340 | 120.100 | 139.390 |
| recursive | hashing | dense | none | 0.611 | 0.533 | 0.541 | 0.531 | 0.295 | 0.596 | 0.400 | 9.190 | 9.720 | 10.940 |
| recursive | hashing | dense | lexical | 0.624 | 0.585 | 0.589 | 0.575 | 0.310 | 0.552 | 0.350 | 10.730 | 11.220 | 16.240 |
| recursive | hashing | hybrid | none | 0.671 | 0.639 | 0.644 | 0.627 | 0.309 | 0.565 | 0.350 | 81.770 | 128.790 | 153.440 |
| recursive | hashing | hybrid | lexical | 0.677 | 0.636 | 0.640 | 0.628 | 0.314 | 0.561 | 0.350 | 83.730 | 131.180 | 152.590 |
| source_aware | hashing | bm25 | none | 0.699 | 0.702 | 0.702 | 0.670 | 0.336 | 0.628 | 0.200 | 75.950 | 127.080 | 151.770 |
| source_aware | hashing | bm25 | lexical | 0.700 | 0.696 | 0.697 | 0.666 | 0.334 | 0.619 | 0.200 | 74.940 | 127.720 | 154.200 |
| source_aware | hashing | dense | none | 0.659 | 0.613 | 0.615 | 0.601 | 0.315 | 0.640 | 0.250 | 9.340 | 9.900 | 13.070 |
| source_aware | hashing | dense | lexical | 0.672 | 0.650 | 0.655 | 0.633 | 0.333 | 0.605 | 0.200 | 11.510 | 14.110 | 18.170 |
| source_aware | hashing | hybrid | none | 0.694 | 0.677 | 0.683 | 0.655 | 0.323 | 0.614 | 0.250 | 86.620 | 140.160 | 162.280 |
| source_aware | hashing | hybrid | lexical | 0.671 | 0.678 | 0.682 | 0.647 | 0.335 | 0.617 | 0.200 | 91.250 | 142.520 | 167.710 |
