# Leaderboard systems on our slice (130 questions with gold docs)

Document recall computed by `evals/compare_leaderboard.py` from the published answer files.
Leaderboard systems searched the full ~500k-doc corpus; we search an 11k-doc slice.

| system | doc_recall | semantic_recall | avg_docs_returned |
|---|---|---|---|
| codos | 0.977 | 1.000 | 2.4 |
| mixedbread | 0.955 | 0.921 | 1.9 |
| minimalrag | 0.890 | 0.763 | 2.0 |
| openai_filesearch | 0.762 | 0.553 | 16.2 |
| bm25 | 0.756 | 0.526 | 10.0 |
| ragflow | 0.729 | 0.579 | 5.2 |
| amazon_q_kendra | 0.727 | 0.500 | 2.2 |
| azure_ai_search | 0.688 | 0.500 | 3.9 |
| vertexai | 0.666 | 0.368 | 4.7 |
| vector | 0.649 | 0.500 | 10.0 |
| langchain | 0.600 | 0.526 | 3.4 |
| llamaindex_semantic_k2 | 0.510 | 0.316 | 1.9 |
