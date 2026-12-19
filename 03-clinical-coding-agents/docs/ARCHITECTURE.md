# Architecture: Multi-Agent ICD-10-CM Coding

[← back to project README](../README.md) · [Interview Q&A](INTERVIEW_QA.md)

## 1. The whole flow

LLM agents (blue) read the note. Deterministic components (green) apply rules and make every final decision.

```mermaid
flowchart TD
    N[Discharge note + setting<br/>inpatient / outpatient] --> X[Evidence Extractor<br/>LLM: findings + quotes + assertion]
    N --> P[Prior<br/>lexical index or TF-IDF LogReg]
    X --> G{{Grounding + NegEx cues<br/>quote must exist in note;<br/>non-present needs a cue word}}
    G --> S[Supervisor<br/>assertion policy by setting<br/>cascade gate]
    P --> S
    S -- "confident prior AND grounded<br/>AND index agrees" --> C[Cascade code]
    S -- "everything else" --> NAV[Hierarchy Navigator x N<br/>LLM picks among real codes,<br/>descends to a billable leaf]
    S -- "negated / outpatient-uncertain" --> D[Dismissed with reason]
    C --> M[Merge duplicates]
    NAV --> M
    M --> R[Guideline Engine<br/>validity, combinations, companions,<br/>Excludes1, etiology, specificity, I.B.5]
    R -- "settled" --> A
    R -- "unsettled only" --> CR[Evidence Critic<br/>LLM: narrow question per flag]
    CR --> A[Arbiter<br/>fixed decision table]
    A -- "repair: navigator" --> NAV
    A -- "repair: extractor" --> X
    A -- "repair: companion" --> NAV
    A -- "accept / review / reject" --> COV[Coverage check<br/>every finding coded or dismissed;<br/>prior codes nobody explained]
    COV --> R2[Guideline Engine again<br/>on the final set]
    R2 --> F[Finalize + sequence]
    F -- "no review, no gaps" --> AUTO[Auto-finalize]
    F -- "otherwise" --> HUM[Human review queue]
    AUTO --> OUT[result.json + audit.jsonl]
    HUM --> OUT

    classDef llm fill:#dbeafe,stroke:#1d4ed8
    classDef det fill:#dcfce7,stroke:#15803d
    class X,NAV,CR llm
    class G,S,R,A,COV,R2,F,P det
```

| Stage | Code | LLM? | Why it is (or is not) an LLM |
|---|---|---|---|
| Evidence Extractor | [`agents/extractor.py`](../src/ccoder/agents/extractor.py) | yes | Reading free text is what models are good at |
| Grounding + cues | [`extractor.locate / cue_assertion`](../src/ccoder/agents/extractor.py) | no | A quote either exists in the note or it doesn't |
| Prior | [`agents/prior.py`](../src/ccoder/agents/prior.py) | no | Cheap and calibrated, gates the fast path |
| Supervisor | [`agents/supervisor.py`](../src/ccoder/agents/supervisor.py) | no | Guidelines II.H / III.C / IV.H are fixed rules |
| Hierarchy Navigator | [`agents/navigator.py`](../src/ccoder/agents/navigator.py) | yes | Picking between real codes needs reading |
| Guideline Engine | [`rules.py`](../src/ccoder/rules.py) | no | The official rules are written down, so code them |
| Evidence Critic | [`agents/critic.py`](../src/ccoder/agents/critic.py) | yes | Judgement where rules run out |
| Arbiter | [`arbiter.py`](../src/ccoder/arbiter.py) | no | An auditor must get the same answer every time |
| Coverage / finalize | [`pipeline.py`](../src/ccoder/pipeline.py) | no | Bookkeeping |

## 2. Assertion policy (Supervisor)

```mermaid
flowchart LR
    F[Finding] --> Q{assertion}
    Q -- present --> CODE[code it]
    Q -- negated --> DIS[dismiss]
    Q -- history --> ZH[code personal history Z code<br/>Z85-Z87]
    Q -- family --> ZF[code family history Z code<br/>Z80-Z84]
    Q -- uncertain --> SET{setting}
    SET -- inpatient --> AS[code as if established<br/>II.H / III.C]
    SET -- outpatient --> SYM[do not code;<br/>code the symptoms - IV.H]
```

The LLM proposes the assertion, and a NegEx-style cue scan overrides it. A non-`present` label stands only
if a cue word sits in the same sentence ("no", "possible", "history of", "mother"…). This rule came from a live
run: qwen3:4b tagged *"68 year old man with type 2 diabetes"* as **history** with no cue at all. A second
live bug: the section header *"History of Present Illness"* matched the history cue, so it is now excluded.

## 3. Hierarchy Navigator: choose, never recall

```mermaid
sequenceDiagram
    participant S as Supervisor
    participant N as Navigator
    participant I as ICD-10-CM FY2027 tree
    participant L as LLM (qwen3:4b, local)
    S->>N: finding "acute on chronic diastolic heart failure"
    N->>I: BM25 over Alphabetic Index + tabular (top 12)
    I-->>N: I50.33, I50.31, I50.32, I50.9, I11.0 ...
    N->>L: pick one code (JSON enum = these codes + NONE)
    L-->>N: I50.33
    N->>I: children of I50.33?
    I-->>N: none, it's a billable leaf
    N-->>S: Candidate(I50.33, path=[I50.33])
    Note over N,L: if a 7th character is required, the LLM picks it<br/>from that category's own 7th-character table
```

The model can only answer with a code from a JSON-schema enum (Ollama `format`). It cannot hallucinate a
code; the worst it can do is pick the wrong real one, which the Guideline Engine and Critic are there to catch.
Answering with the code string rather than an option number fixed a real failure: with numbered options
and a long excerpt, qwen3:4b answered "none of these fit" when J18.9 was option 3.

## 4. Guideline Engine rules

| Rule | What it does | Citation (FY2027) | Outcome |
|---|---|---|---|
| R-VALID | billable leaf; 7th character + X placeholder | I.B.2, I.A.4, I.A.5 | repair (navigator) |
| R-COMBO-DM | E11.9 + N18.x → E11.22 (keep N18.x); other E11 complication + CKD → add E11.22 | I.A.15 "With", I.C.4.a | rewrite |
| R-COMBO-HTN | I10 + CKD → I12.9 / I12.0; I10 + HF → I11.0; I10 + HF + CKD → I13.0 / I13.2 | I.C.9.a.1–3 | rewrite |
| — unless | "not related / unrelated / not due to" near the finding | I.C.9.a.2 | no rewrite |
| R-ADDL | E11.22 / I12 / I13 need N18.x; I11.0 / I13.0 / I13.2 need I50.x | tabular "use additional code" | repair (companion) |
| R-ADDL-DOC | any of the 793 "use additional code" / 326 "code also" notes whose concept is **written in the note** but not coded (e.g. E11.9 + "on insulin" → Z79.4; ESRD + "hemodialysis" → Z99.2) | tabular notes | repair (companion) |
| — not enforced | Excludes2 (both codes may be reported together) | I.A.12.b | none, by design |
| R-EXCL1 | both codes reported despite an Excludes1 note, via code ranges | I.A.12.a | Critic picks one |
| R-MANIF | manifestation / "code first" without its etiology code | I.A.13 | review |
| R-SPEC | "unspecified" code → is more detail documented? | I.A.9.b, I.B.2 | Critic |
| R-GROUND | code wording shares little with the finding | — | Critic |
| R-SYMPTOM | R-code alongside definitive diagnoses | I.B.5 | Critic: integral → reject |

## 5. Arbiter decision table ([`arbiter.py`](../src/ccoder/arbiter.py))

| Situation | Round < 2 | Final round |
|---|---|---|
| no code found | repair: extractor (round 0) | review |
| invalid code | repair: navigator | review |
| missing companion | repair: companion | review |
| Excludes1, Critic kept the other | reject | reject |
| Excludes1 unclear | review | review |
| Critic: more specific documented | repair: navigator (with the detail as feedback) | review |
| Critic: unsupported + assertion contested | repair: extractor | review |
| Critic: unsupported | repair: navigator | review |
| Critic: integral symptom | reject (I.B.5) | reject |
| rules settled it | accept | accept |
| Critic: supported | accept | accept |

## 6. Data boundary (PhysioNet DUA)

```mermaid
flowchart LR
    subgraph Laptop[This machine]
        M[(data/mimic/ - git-ignored)] --> PIPE[pipeline]
        PIPE --> OL[Ollama localhost:11434<br/>qwen3:4b]
        PIPE --> RES[(results/mimic_*/ - git-ignored)]
    end
    PIPE -. "refused by llm.py:<br/>non-local host, *-cloud models" .-x API[Remote LLM APIs]
    RES -. "only aggregate metrics<br/>copied out by hand" .-> GIT[(GitHub)]
```

[`llm.py`](../src/ccoder/llm.py) raises `DataUseViolation` for any host other than localhost and for Ollama
`*-cloud` models, which proxy to a remote service. This machine has two installed
(`gpt-oss:120b-cloud`, `deepseek-v3.1:671b-cloud`), so the guard is not hypothetical. It is tested in
[`test_rules_and_icd.py`](../tests/test_rules_and_icd.py).
