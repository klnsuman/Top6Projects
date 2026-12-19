# Interview Q&A: Enterprise Search (Production RAG)

[← back to project README](../README.md) · [Architecture diagrams](ARCHITECTURE.md)

Each answer has three parts:
**Say this** (a 30–60 second spoken answer), **Show this** (links to the exact code), and
**Follow-up traps** (the next question an interviewer usually asks).

**How to use this:** read the code link, run it (`make ask Q="..."`), then say the answer out loud without notes.
Interviewers for Agentic AI roles care less about definitions and more about *"what did YOU measure and change?"*
Every answer below ends with something you actually did in this repo.

---

## A. System design

### Q1. Walk me through your system end to end.
**Say this:** "It's an internal Q&A engine over Slack, Jira, Confluence and email. Ingestion normalizes every
source into one Document schema, removes duplicates, and attaches ACL groups. Chunking is source-aware, with a contextual
header on each chunk. I index each chunk twice, in a BM25 inverted index and in a vector store. At query time I
filter by the user's permissions, take the top 30 from each retriever, fuse them with Reciprocal Rank Fusion, and
rerank down to 5. The LLM must end every sentence with a citation marker. A verifier checks each marker and
each claim, retries once with feedback, and then either drops unsupported sentences or refuses. Every stage is
timed, so I can report p95/p99 per stage."

**Show this:** the whole flow in one class: [`SearchEngine`](../src/esearch/pipeline.py#L35-L110) ·
[diagram](ARCHITECTURE.md#2-one-request-retrieve--verify--answer)

**Follow-up traps:** *"Why not just use a framework like LangChain?"* → "I could, but I wanted to own each stage
so I could measure it. Frameworks hide where the latency and the recall loss come from. In production I'd happily
use one for the plumbing, as long as I keep the eval harness."

### Q2. Why normalize sources into one schema?
**Say this:** "Each source has its own shape. Slack is a thread of messages, Jira has fields plus comments, and email has
headers. If chunking, retrieval and citations had to handle each shape, every feature would need four versions.
I normalize once at the edge, and everything downstream only sees `Document`. New sources, or an external
benchmark, plug in by writing one small function."

**Show this:** [normalizers](../src/esearch/ingest.py#L16-L64) · [`Document` schema](../src/esearch/schema.py#L8-L20) ·
[external dataset adapter](../data/convert_external.py)

### Q3. How do you handle permissions (ACLs)? Where in the pipeline?
**Say this:** "Every doc carries `allowed_groups`. I filter **at retrieval, before the LLM sees anything**. If you
filter after generation, the model may already have used a restricted doc's content in its answer. Filtering also
shrinks the candidate list, so I over-fetch 3x when a filter is active, otherwise the user would get fewer
than k results."

**Show this:** [ACL filter + over-fetch](../src/esearch/pipeline.py#L56-L75) ·
[test proving `eng` can't see HR salary bands](../tests/test_pipeline.py#L67-L71)

**Follow-up traps:** *"What if ACLs change in the source system?"* → "Sync them in the ingestion job and store
them as vector-DB metadata filters, so you don't re-embed. Group membership is resolved at query time from the
identity provider."

---

## B. Chunking & embeddings

### Q4. What chunking strategies did you compare, and which won?
**Say this:** "Three: fixed word windows with overlap, recursive (paragraph, then sentence, then words, packed greedily), and
source-aware. Source-aware keeps each Slack message or Jira comment whole and prefixes every chunk with
`[source] title`. Source-aware raised answer accuracy from **0.63 to 0.97**. The reason: a Jira comment like
'Root cause: the fraud-check call had no timeout' doesn't contain 'OPS-1423'. Only the header ties it to the
ticket the user asked about."

**Show this:** [three chunkers](../src/esearch/chunking.py#L35-L86) · [header logic `_make`](../src/esearch/chunking.py#L25-L32) ·
[results grid](../results/experiments.md)

**Follow-up traps:** *"How do you choose chunk size?"* → "Run it as an experiment, not a guess. Small chunks give better
precision but lose context. Large chunks give better recall but add noise and tokens. I sweep size with `--chunk-size`
and watch context precision and answer accuracy together."

### Q5. Tell me about a bug your evals caught.
**Say this:** "In the per-question-type breakdown, `exact_id` answer accuracy was 0.08 while everything else was
fine. I traced it to my chunk packer: it joined units with spaces, so a Slack thread became one long run-on
'sentence' and Jira comments merged with the summary line. I changed it to join with newlines, and `exact_id` went
to 1.0. Without slicing by question type, the average hid it."

**Show this:** [the fixed `_pack`](../src/esearch/chunking.py#L42-L61) · [per-tag eval code](../evals/run_eval.py#L99-L110)

### Q6. Which embedding model would you use and why? What's the hashing embedder?
**Say this:** "For English enterprise text, I'd start with a small, strong open model like `bge-small-en-v1.5`
(384 dimensions, fast on CPU) and test a larger one only if the eval says recall is the bottleneck. BGE expects an
instruction prefix on the **query side only**, which is easy to forget. The hashing embedder is a no-download
baseline, built from feature-hashed words and character trigrams, so the project and CI run offline. It handles spelling
variants but not real synonyms, which is exactly why hybrid retrieval and a real model matter."

**Show this:** [embedders + query prefix + LRU query cache](../src/esearch/embeddings.py#L32-L77)

**Follow-up traps:** *"When would you fine-tune embeddings?"* → "When the domain has jargon the base model
doesn't understand and recall stays low. Mine hard negatives from your own logs, then train with contrastive loss."

### Q7. Vector store choice: flat vs HNSW vs IVF-PQ?
**Say this:** "Flat (exact) search is O(n) per query, but at ~1M vectors on one machine it's often fast enough and has
perfect recall. HNSW is a graph index with sub-linear search and very high recall, but it uses more memory. IVF-PQ compresses
vectors and is the choice for 100M+ vectors, at some cost in recall. My code has numpy exact search and FAISS flat/HNSW
behind one interface. I normalize vectors so inner product equals cosine similarity."

**Show this:** [vectorstore.py](../src/esearch/vectorstore.py#L14-L48) (note `argpartition`: an O(n) top-k instead of a full sort)

---

## C. Retrieval: hybrid search & reranking

### Q8. Why hybrid search? Isn't semantic search enough?
**Say this:** "Enterprise queries mix two kinds of need. Exact tokens like ticket IDs, error codes and product names are
where BM25 is strong and embeddings are weak. Paraphrases like 'my laptop is overheating, how do I get a new one' are where
embeddings are strong and BM25 misses. Hybrid gets both. In my grid, hybrid + rerank had the best recall and precision
together. On the real EnterpriseRAG-Bench subset, BM25 alone (recall 0.71) actually beat dense-only retrieval
(0.61–0.66) even with BGE, because internal jargon and IDs are exact strings that general embedders don't know.
Hybrid edged ahead (0.72). The leaderboard's own baselines agree on the same questions: BM25 0.76 vs
text-embedding-3-large 0.65. That's why you measure instead of assuming."

**Show this:** [BM25 from scratch](../src/esearch/bm25.py#L15-L46) · [tokenizer that keeps `OPS-1423` whole](../src/esearch/text.py#L12-L30)

### Q9. Explain Reciprocal Rank Fusion. Why not add the scores?
**Say this:** "BM25 scores have no upper bound, and cosine scores sit in [-1, 1], so adding them needs fragile per-query
normalization. RRF only uses **ranks**: score = Σ 1/(k + rank). It doesn't care about score scale, it has one knob (k=60 is
standard), and it rewards documents that both retrievers rank highly."

**Show this:** [hybrid.py, the whole thing is 8 lines](../src/esearch/hybrid.py#L1-L26) ·
[test: doc in both lists wins](../tests/test_pipeline.py#L62-L64)

**Follow-up traps:** *"What does k do?"* → "Larger k flattens the curve, so lower-ranked items count relatively more. Smaller k
makes the top ranks dominate."

### Q10. Bi-encoder vs cross-encoder: why rerank?
**Say this:** "A bi-encoder embeds the query and the chunk **separately**, so you can pre-compute chunk embeddings.
It's fast but shallow. A cross-encoder reads (query, chunk) **together** through one transformer, so it judges
relevance much better, but it needs one model call per candidate. So: retrieve ~30 cheaply, then rerank to 5.
Reranking is also where I added a small **recency prior**, so the 2025 PTO email beats the stale 2024 wiki page.
It only boosts chunks that are already relevant."

**Show this:** [rerankers](../src/esearch/rerank.py#L20-L63) (see recency term on line 43)

**Follow-up traps:** *"Reranker cost on p99?"* → "It scales with the number of candidates. Lower `candidate_k`, use a smaller
cross-encoder, run it on GPU in batches, or skip reranking when BM25 and dense already agree on the top hit."

---

## D. Grounding & citations (the core differentiator)

### Q11. How do you *enforce* citations, rather than just asking for them?
**Say this:** "Prompting isn't enforcement. I number the chunks S1 to S5, and the prompt requires a marker on every
sentence. Then a verifier checks three things: (1) is the marker valid? S7 when only five chunks exist is a hallucinated
citation; (2) coverage, meaning what fraction of sentences have a valid marker; (3) support, meaning do the sentence's
content words actually appear in the cited chunk. If it fails, I retry **once** with the specific failures as feedback,
a small self-correction loop. If it still fails, I drop unsupported sentences, and if nothing is left, the system
refuses. No citation, no claim."

**Show this:** [verifier `check` + `enforce`](../src/esearch/citations.py#L67-L98) ·
[retry loop](../src/esearch/pipeline.py#L84-L110) · [system prompt](../src/esearch/generate.py#L17-L25) ·
[test with a fake LLM that hallucinates [S9] then fixes it](../tests/test_pipeline.py#L105-L122)

**Follow-up traps:** *"Lexical overlap is weak. A sentence can overlap and still be wrong."* → "Agreed. It's a cheap first
gate. In production I'd add an NLI entailment model or an LLM-as-judge on a sample of traffic, and track faithfulness
over time."

### Q12. How does your system say "I don't know"?
**Say this:** "In two places. Before generation: if no retrieved chunk covers enough of the question's content
words, it abstains. That's what makes 'parental leave policy' refuse instead of answering with the PTO policy just
because both mention 'policy'. After generation: the citation verifier refuses when nothing is grounded. I measure
this with **refusal accuracy** on unanswerable questions, including a question that is only unanswerable *for that user*
because of ACLs. It scored 1.0."

**Show this:** [abstain threshold](../src/esearch/generate.py#L31-L45) · [refusal metric](../evals/run_eval.py#L27-L47)

### Q13. Two sources conflict (old wiki vs new email). What happens?
**Say this:** "That's the most common enterprise failure: stale docs. I handle it in three layers. Each chunk carries its
date, and the reranker has a recency prior. The LLM prompt says to prefer the most recent or authoritative
source and say there's a conflict. And it cites both, so the user can see it. My eval tags these as `conflict`, and
that slice has the lowest context precision (0.42), so it's the next thing I'd improve, for example by marking pages
as superseded during ingestion."

**Show this:** [conflict QA items](../data/generate_sample.py) (search `conflict`) · [per-tag results](../results/best_by_tag.md)

---

## E. Evaluation

### Q14. Define context recall and context precision. How are they different?
**Say this:** "**Context recall**: of the evidence the answer *needs*, what fraction did I retrieve? It's
|gold ∩ retrieved| / |gold|. Low recall means the LLM can't answer, however good it is. **Context precision**
is rank-aware: the average of precision@k over the positions where relevant chunks appear. It rewards putting the
right chunk **first**, because noise at the top of the context is what causes confident wrong answers. Recall is
'did we find it', precision is 'did we rank it well and avoid noise'."

**Show this:** [metrics.py](../evals/metrics.py#L23-L44) · [unit test with worked examples](../tests/test_pipeline.py#L97-L102)

**Follow-up traps:** *"No gold labels in real life?"* → "Use RAGAS-style LLM-judged versions: an LLM checks whether
each statement in a reference answer is supported by the retrieved context. Bootstrap a gold set from user feedback,
from questions resolved in support tickets, and from synthetic questions generated per document."

### Q15. What other metrics do you track?
**Say this:** "Retrieval: MRR and nDCG@5. Generation: answer accuracy against key facts, **citation precision** (of the docs
the answer cited, how many were real evidence, which catches citation padding), grounded rate, and refusal accuracy.
Systems: p50/p95/p99 latency per stage, plus throughput. I also slice every metric by question type, because averages
hide failures."

**Show this:** [run_eval.py](../evals/run_eval.py#L27-L56)

### Q16. How do you stop quality regressions?
**Say this:** "The eval runs in CI on every pull request that touches the project, next to the unit tests. A change that
helps paraphrase questions but breaks exact-ID lookups shows up in the per-tag table before it merges."

**Show this:** [CI workflow](../../.github/workflows/enterprise-search-ci.yml)

---

## F. Latency & production

### Q17. Why p95/p99 instead of average latency?
**Say this:** "Averages hide the pain. A p99 of 4s means 1 in 100 requests waits at least 4s, and a page that
makes 10 searches hits that tail about 10% of the time. SLAs are written on percentiles."

### Q18. Tell me about a latency problem you found.
**Say this:** "I load-tested with 8 concurrent workers and recorded per-stage timings. End-to-end p99 was 43ms, but
BM25, fusion and reranking were all under 1ms. The whole tail was in the **dense vector search**, which had p50 0.65ms
and p99 42ms. The cause was thread oversubscription: numpy's BLAS spins up its own thread pool for each matrix multiply,
competing with my 8 request threads. Pinning BLAS to one thread **halved p99 to 21ms and raised throughput 49%**, while p50
went up slightly. I'd make that trade every time for a user-facing service."

**Show this:** [per-stage timers](../src/esearch/pipeline.py#L28-L32) · [load test](../evals/latency_bench.py) ·
[before](../results/latency.txt) / [after](../results/latency_blas1.txt)

### Q19. With a real LLM, generation dominates latency. How do you cut it?
**Say this:** "In rough order of impact: stream tokens so time-to-first-token is what users feel; keep the context to
the top 5 reranked chunks, not 20; use lower reasoning effort for short factual answers (I default Claude to `low` effort);
cache answers for repeated questions; put the stable system prompt first so prompt caching works; and only run the
retry path when verification fails, which keeps it out of p50."

**Show this:** [Claude generator](../src/esearch/generate.py#L59-L86) · [settings](../src/esearch/config.py#L9-L34)

**Follow-up traps:** *"What if the LLM provider refuses or errors?"* → "Check `stop_reason` before reading content and
treat a refusal as 'not found'. Enable the server-side fallback model. Return rate-limit errors (429) to the client
so it backs off, and handle other API errors separately."

### Q20. How would you scale this to 10M documents and 1,000 QPS?
**Say this:** "Separate ingestion from serving. Ingestion becomes streaming: webhooks or CDC from each source,
incremental upserts, and tombstones for deletes. Serving moves to a managed vector DB with HNSW and metadata (ACL)
filters, plus a search engine like OpenSearch for BM25, or one engine that does both. Run the reranker on GPU in batches.
Scale API workers horizontally with no state in the workers. Add an answer cache, and protect the LLM with rate limits
and fallbacks. Keep the same eval harness and run it on shadow traffic."

**Show this:** [deployment view](ARCHITECTURE.md#4-deployment-view)

---

## G. Agentic extensions (where this project goes next)

### Q21. How would you make this "agentic"?
**Say this:** "Turn retrieval into tools: `search(query, source_filter)`, `get_ticket(key)`, `get_thread(url)`. Then let the
model plan. For a multi-hop question like 'what caused the checkout incident and what rule came out of it', it searches
Jira, reads the ticket, and searches Slack for the follow-up. Keep the same citation verifier as the final step, cap
the number of tool calls, and evaluate with the same labelled set, so you can *prove* the agent beats one-shot RAG
before paying for the extra latency."

### Q21b. What dataset did you evaluate on?
**Say this:** "Two. A small synthetic corpus I built for tests and fast experiments, including ACL cases the benchmark
doesn't have. And the official EnterpriseRAG-Bench from Onyx: I used the Confluence and Jira subset, which is 11k real
benchmark docs and the 130 official questions answerable from those sources. Recall at top-5 was 0.72. I also scored
12 leaderboard systems' published answers on those same questions. They searched the full 512k corpus, so it's not a
fair ranking, but it puts my numbers in context: close to the BM25 baseline, about 25 points behind the agentic leaders."

**Show this:** [converter](../data/convert_erb.py) · [results](../results/erb_bench_bge/experiments.md) · [leaderboard comparison](../evals/compare_leaderboard.py)

### Q22. What would you do differently with more time?
**Say this:** "I already ran it on a real benchmark subset, and the gaps are clear: multi-document questions
(completeness recall 0.37) and refusing when info isn't there. So next: a cross-encoder reranker, then an agentic
retrieval loop (query rewriting, repeated search, an 'enough evidence?' check), measured against the same 130 questions
where the top agentic leaderboard system reaches 0.98 recall. Replace lexical support with
an NLI faithfulness check. Mark superseded docs during ingestion to fix the conflict slice. Add online feedback
(thumbs up/down) linked to the retrieved chunk IDs, to mine hard negatives for fine-tuning."

---

## 60-second project pitch (memorize this)

> "I built a production-style RAG search engine over Slack, Jira, Confluence and email with enforced citations.
> It uses hybrid retrieval (BM25 plus dense, fused with Reciprocal Rank Fusion), a reranker, and a verifier that checks every
> sentence's citation, retries once, and refuses rather than guess. I ran a chunking-by-retrieval-by-reranker
> experiment grid. Source-aware chunking with contextual headers took answer accuracy from 63% to 97%, and the
> system refused 100% of unanswerable or permission-blocked questions. On latency, I profiled each stage under load,
> found BLAS thread contention in vector search, and halved p99. Everything is evaluated in CI, so regressions
> are caught before merge."
