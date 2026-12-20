# 03 · Multi-Agent Clinical Coding (ICD-10-CM) with Grounded Evidence and Guideline Rules

A multi-agent system that reads a discharge summary and assigns **ICD-10-CM FY2027** codes. Every code comes
with the exact evidence quote, the path walked through the official code tree, the guideline rules it passed
(with citations), a confidence score and a route: **auto-finalize** or **human review**. It runs entirely on a
**local open model** (qwen3:4b via Ollama), which is what the MIMIC data-use agreement requires.

The design rule is **LLMs read, code decides**:

- **LLM agents:** an Evidence Extractor, a Hierarchy Navigator (one per finding) and an Evidence Critic.
- **Deterministic code:** the assertion policy, a Guideline Engine (combination codes, Excludes1, required
  companions, etiology/manifestation, specificity, integral symptoms), the Arbiter, the coverage check and the
  final routing.

[Architecture diagrams](docs/ARCHITECTURE.md) · [Interview Q&A (answers linked to code)](docs/INTERVIEW_QA.md)

```mermaid
flowchart LR
    N[note] --> X[Extractor<br/>LLM]
    X --> S[Supervisor<br/>policy + cascade]
    S --> V[Navigator x N<br/>LLM, enum of real codes]
    V --> R[Guideline Engine]
    R --> C[Critic<br/>LLM, unsettled only]
    C --> A[Arbiter]
    A -- repair --> V
    A --> K[Coverage + final rules]
    K --> O{auto-finalize<br/>or human review}
    classDef llm fill:#dbeafe,stroke:#1d4ed8
    class X,V,C llm
```

## Data

| Source | What it gives | Access | In this repo |
|---|---|---|---|
| [ICD-10-CM FY2027](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2027/) (CDC/NCHS) | Tabular list + Alphabetic Index XML: 47k tabular nodes (23.5k billable leaves before 7th-character expansion), 63k index entries, every Excludes1 / code-first / 7th-character note | public | `make data` downloads it |
| ICD-10-CM Official Guidelines FY2027 | The rules the Guideline Engine and Supervisor implement, cited by section | public | cited in [`rules.py`](src/ccoder/rules.py) |
| [MIMIC-IV demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/) | 100 patients, **real human-assigned** ICD-10 codes (123 admissions, 2,313 codes), no notes | public (ODbL) | `make data` downloads it |
| Synthetic notes ([`build_notes.py`](data/synthetic/build_notes.py)) | 20 discharge / clinic notes I wrote, each aimed at a guideline behaviour, with gold codes validated as FY2027-billable | written here | committed |
| [MIMIC-IV-Note 2.2](https://physionet.org/content/mimic-iv-note/2.2/) + MIMIC-IV 3.1 `diagnoses_icd` | 331k real discharge summaries with gold ICD codes | **credentialed** (PhysioNet). Application pending | loader + split + eval built, tested on a fake fixture |

> **MIMIC status:** I don't have credentialed access yet. Everything that needs it is built and tested
> against a fixture in the exact MIMIC file layout ([`test_mimic_loader.py`](tests/test_mimic_loader.py)).
> On access, run `make prior eval-mimic`. The data-use guard
> ([`llm.py`](src/ccoder/llm.py)) refuses any non-localhost model and Ollama `*-cloud` models, and
> `results/mimic*/` is git-ignored because it quotes note text.

## Results

### 1. Live run: 20 synthetic notes, qwen3:4b on a 16 GB M4 laptop (`make eval`)

[`results/synthetic_qwen3-4b/`](results/synthetic_qwen3-4b/) has the predictions, a full audit trail and the summary.

| Metric | Value |
|---|---|
| Micro P / R / F1, full code | **0.77 / 0.73 / 0.75** (40 TP, 12 FP, 15 FN) |
| Micro F1, 3-character category | 0.81 |
| Exact match per chart | 6 / 20 |
| Precision by path | rule rewrites **1.00** · cascade **0.95** · navigator 0.63 |
| Auto-finalized charts | 1 / 20 (5%), exactly right. History: 5/20 at 0.75 precision → 2/20 at 1.00 after the critic gate → 1/20 after the model-confidence floor |
| Codes accepted vs. sent to review | 21 accepted at **0.90** precision · 31 in review at 0.68 (before the confidence floor: 33 at 0.82 · 19 at 0.68) |
| LLM calls | 20 extractor · 68 navigator · 61 critic (3 failed → routed to review), about 7 small prompts per note |
| Latency | 28 s per note on average (9–50 s); 9.3 min total, one worker |

What the errors show. Honest reading: synthetic notes I wrote are an integration test, not a benchmark.

- **Combination rules work.** Every rule-generated code was correct (I12.9, I11.0, I13.0, E11.22).
  Hypertension + CKD / heart failure is exactly the case small models get wrong on their own.
- **Biggest recall loss is the extractor skipping history sections.** In s06 it returned only "acute kidney
  injury" and missed personal history of colon cancer, family history of breast cancer and former smoker. The
  lexical prior wasn't confident enough to raise a coverage gap. A MIMIC-trained prior is the planned fix.
- **Worst failure, now gated: s12.** The extractor listed a *test order* ("venous duplex ordered"). The
  navigator mapped it to Q43.4 *duplication of intestine*, and the lexical grounding check passed because the
  index entry is "Duplex, duplication". In the first run that chart was **auto-finalized**. Fix: every
  navigator-chosen code now needs the Critic to confirm the evidence documents the condition
  ([`rules.py`](src/ccoder/rules.py) `_verify_navigated`, test
  `test_navigated_code_needs_critic_confirmation_before_auto_finalize`). The codes are still wrong, but the
  chart now goes to a human. Same F1 (the gate changes routing, not codes), 18 more critic calls,
  auto-finalize precision 0.75 → 1.00.
- **Specificity misses go both ways:** E78.00 vs E78.5, N18.5 vs N18.6 (ESRD), R30.0 vs N30.00. These are
  the cases the Critic's "more specific?" question is for, and a 4B model answers them unreliably.
- **The outpatient rule worked as written:** "Rule out DVT" was dismissed under IV.H (outpatient), and "Possible
  migraine" was not coded.

### 2. How much can you trust the model's own confidence?

Every Navigator and Critic answer is a choice from a JSON-schema enum, so Ollama's token log-probabilities give a
probability for each allowed option ([`confidence.py`](src/ccoder/confidence.py)). Ollama reports these before the
schema mask, so tokens the schema forbids are dropped and the rest renormalised. A navigated code's confidence
is the probability of its whole path, times the Critic's P(supported). Below `CCODER_MIN_CONF` (0.9) a code can't
be auto-accepted ([`arbiter.py`](src/ccoder/arbiter.py)).

Reliability on the 34 model-scored codes of this run ([`calibration.json`](results/synthetic_qwen3-4b/calibration.json),
`python -m evals.calibration`):

| Model confidence | Codes | Mean confidence | Actually correct |
|---|---|---|---|
| < 0.50 | 2 | 0.44 | 0.00 |
| 0.50 – 0.80 | 10 | 0.66 | 0.70 |
| 0.80 – 0.90 | 8 | 0.86 | 0.63 |
| 0.90 – 0.95 | 2 | 0.92 | 0.50 |
| 0.95 – 0.99 | 4 | 0.97 | 0.75 |
| ≥ 0.99 | 8 | 0.996 | **0.75** |

**ECE = 0.20.** qwen3:4b is overconfident: a quarter of the codes it was 99.6% sure about are wrong. In a probe
before this run it chose I48.91 (*unspecified* AF) with p = 0.97 for a note that said "paroxysmal" (I48.0).
What the floor did here:
- It sent 11 codes to review: 4 wrong ones caught (R52, R07.81, R30.0, R05.9) and 7 correct ones held back.
- Accepted-code precision rose from 0.82 to 0.90. The auto-finalize rate fell to 5%.

Raw confidence is a weak signal on a 4B model and only 34 codes here, so the next step is to fit a calibrator
(temperature scaling or isotonic regression) on the MIMIC validation split. Then pick the floor for a target
precision, not by eye.

### 3. Guideline Engine on real human coding: MIMIC-IV demo (`make rules-demo`)

123 admissions and 2,313 ICD-10 codes assigned by professional coders, run through the deterministic rules
([`results/rules_on_mimic_demo.json`](results/rules_on_mimic_demo.json), codes only):

| Finding | Count |
|---|---|
| Codes **not valid in FY2027** (e.g. N18.3 → now N18.30/31/32, E87.2, I27.2) | 105 (4.5%) |
| Admissions where combination rules would rewrite the human code set | 8 / 123 |
| Excludes1 pairs reported together | 22 flags (some are allowed exceptions, so Excludes1 goes to the Critic, never auto-reject) |
| "Code first" / manifestation without its etiology | 20 |
| Admissions with no hard flag | 51 / 123 |
| *Strict* reading of all 793 "use additional code" notes | **1,470 unsatisfied notes, failing 115 / 123 admissions**, so they can't be mandatory (see below) |

Takeaway: you cannot score a 2008–2019 dataset against a 2027 code set without mapping, and an Excludes1
rule that auto-rejected would fire on accepted human coding. Both shaped the design.

### 4. Data-driven "use additional code" rule: measure first, then decide its strength

All 793 *use additional code* and 326 *code also* notes are parsed from the FY2027 tabular list. A strict reading
("every note must be satisfied") fires on 115 of 123 accepted human-coded MIMIC admissions, because most
notes are "if applicable" lists of alternatives (I25.10 lists five tobacco codes). So the rule has two strengths
([`rules.py`](src/ccoder/rules.py)):

- **Hard (`R-ADDL`):** guideline-mandated companions: E11.22 / I12 / I13 need N18.x; I11.0 / I13 need I50.x.
- **Documented (`R-ADDL-DOC`):** a generic note fires only when the concept it names is *written in this chart*
  and nothing on the chart codes it. The Arbiter then sends a targeted companion repair to the Navigator.

Checked without an LLM on the 20 synthetic notes:
- Removing a code from a gold chart and seeing whether it's re-detected: 8 detections. The generic notes add
  2 the hand-written rule can't catch: Z79.4 insulin and Z99.2 dialysis.
- False alarms on complete gold charts: 1 of 20. In s09, "insulin drip then transitioned to oral agents" is a
  real I.C.4.a.3 judgement call (temporary insulin isn't coded), so review is the right outcome.

### 5. What the first live run changed

All 51 offline tests passed before the first live run, and the first live run was still bad: 4+ minutes
per note and wrong codes. Every fix below came from reading the audit trail, and each has a regression test:

| Live symptom | Cause | Fix |
|---|---|---|
| a wrong chart was auto-finalized (s12) | lexical grounding accepted a test order mapped to Q43.4 | Critic must confirm every navigator code |
| one call took 4 min | schema-constrained decoding with no output cap; 4 threads on 16 GB | `num_predict` per agent; 1 worker by default |
| current diabetes coded as history | header "History of Present Illness" matched the cue | lookahead; non-present labels need a cue word |
| fever, cough, eGFR became findings | extractor prompt too broad | I.B.5 in the prompt + R-SYMPTOM rule + Critic |
| navigator said "none" with J18.9 listed | numbered options + long excerpt confused a 4B model | answer by code enum (A/B tested 3 formats) |
| Z79.620 fast-tracked instead of Z79.01 | ancestor index terms leaked into every child; garbled paraphrase | per-code terms; index second opinion; ground on the quote too |


## Quick start

```bash
make setup          # uv venv + deps
make data           # ICD-10-CM FY2027 + MIMIC-IV demo (public, ~37 MB)
make test           # offline: scripted model, real code set (~5 s)
make rules-demo     # Guideline Engine on human-coded MIMIC demo admissions
ollama pull qwen3:4b && make eval    # 20 synthetic notes on the local model
```

Code a single note:

```bash
echo "Assessment: 1. Essential hypertension. 2. CKD stage 4." | PYTHONPATH=src .venv/bin/python -m ccoder.cli - --setting outpatient
```

## Layout

```text
src/ccoder/
  icd.py            ICD-10-CM FY2027 tree: billability, 7th chars, notes, Excludes1 ranges, BM25 index search
  llm.py            local Ollama client (JSON-schema output, token logprobs) + data-use guard + FakeLLM
  confidence.py     option probabilities from logprobs under constrained decoding
  agents/extractor.py   findings with grounded quotes; NegEx-style cue override
  agents/prior.py       lexical-index prior; TF-IDF + LogReg prior (train on MIMIC)
  agents/supervisor.py  assertion policy (II.H / III.C / IV.H), cascade gate
  agents/navigator.py   choose-don't-recall descent to a billable leaf
  agents/critic.py      narrow LLM checks for unsettled codes
  rules.py          Guideline Engine with FY2027 citations
  arbiter.py        fixed decision table, typed repair, 2-round budget
  pipeline.py       orchestration, coverage check, final rules pass, sequencing, audit
  mimic.py          MIMIC-IV-Note + diagnoses_icd loader, subject-level split
evals/              run_eval.py, metrics.py, calibration.py, rules_on_mimic_demo.py, train_prior.py
tests/              56 offline tests (scripted model + real FY2027 code set)
```

## Resume bullets

- Built a multi-agent ICD-10-CM coding system (extractor, hierarchy navigator, critic) on a **local 4B model**
  (micro-F1 0.75 on 20 guideline-targeted notes; deterministic combination-code rewrites 100% precise),
  with a deterministic guideline engine implementing FY2027 combination, Excludes1, companion-code and
  assertion rules (II.H / III.C / IV.H), and every decision cited and audited.
- Removed code hallucination by construction: the navigator answers through a **JSON-schema enum of real codes**
  and descends the official tree to a billable leaf.
- Ran the rule engine against **2,313 human-assigned MIMIC-IV codes**: 4.5% are invalid in FY2027 and
  combination rules fire on 8 of 123 admissions. These are concrete data-drift findings for code-set versioning.
- Enforced the PhysioNet DUA in code (local-only model client; cloud models refused) and kept the pipeline
  runnable on MIMIC-IV-Note with one command once access is granted.
