# Interview Q&A: Multi-Agent Clinical Coding (ICD-10-CM, MIMIC-IV)

[← back to project README](../README.md) · [Architecture diagrams](ARCHITECTURE.md)

Each answer has **Say this** (30–60 s out loud), **Show this** (the exact code) and **Follow-up traps**.
Practise by running `make test`, then `make rules-demo`, then answering without notes.

---

## A. The problem and the data

### Q1. What is clinical coding and why is it hard for an LLM?
**Say this:** "After a hospital stay, a coder reads the discharge summary and assigns ICD-10-CM codes. They
drive billing, quality metrics and research. There are about 74,000 billable codes, and the official
guidelines change how you code the same words. 'Possible pneumonia' is coded as pneumonia for an inpatient
and is *not* coded for an outpatient. Diabetes plus CKD must become one combination code plus a stage code.
Small LLMs fail in three predictable ways: they invent codes that don't exist, they ignore negation and
uncertainty, and they don't know the combination rules. My design gives each failure its own fix: choosing
instead of recalling, grounded assertions, and a deterministic rule engine."

**Show this:** [`icd.py`](../src/ccoder/icd.py) (code set) · [`rules.py`](../src/ccoder/rules.py) · [flow](ARCHITECTURE.md#1-the-whole-flow)

**Follow-up traps:** *"Why not fine-tune a classifier like PLM-ICD?"* → "That's the strongest approach for the
top-50 codes and I'd use one as the prior. But a classifier gives no evidence span or rule trail, and it
can't code a rare code it never saw. The agent pipeline explains every code and routes doubt to a human.
They are complementary: the TF-IDF prior slot in [`prior.py`](../src/ccoder/agents/prior.py) is where a PLM-ICD model goes."

### Q2. What data did you use, and why can't I see MIMIC results?
**Say this:** "Three sources. First, the official FY2027 ICD-10-CM tabular list and index from CDC, parsed into a
tree with every note (Excludes1, code first, 7th characters). Second, the public MIMIC-IV demo: 100 patients
with real human-assigned ICD-10 codes but no notes. I use it to test the rule engine against professional
coding. Third, 20 synthetic discharge notes I wrote, each aimed at one guideline behaviour. Full MIMIC-IV-Note
needs PhysioNet credentialing, and I've applied. The loader, the split and the eval command are built and
tested on a fake fixture in the exact file format, so the day access arrives it's one command."

**Show this:** [`mimic.py`](../src/ccoder/mimic.py) · [`test_mimic_loader.py`](../tests/test_mimic_loader.py) · [`build_notes.py`](../data/synthetic/build_notes.py)

**Follow-up traps:** *"How would you split MIMIC?"* → "By patient, never by admission, or the same patient's
style leaks across splits. I use the published Nguyen et al. 2023 hadm_id lists when present, else a
deterministic subject-hash split." *"Any version issue?"* → "Yes. MIMIC codes are 2008–2019 era; 4.5% of
demo codes are not valid in FY2027 (N18.3 was split into N18.30/31/32). You must score against the code set
in force at discharge, or map."

### Q3. What are the data-use rules for MIMIC notes with LLMs?
**Say this:** "The PhysioNet DUA forbids sending the data to third parties. Their guidance on LLMs says not
to send notes to an online API unless it guarantees no retention, no training and no human review, and
local models are the recommended route. So the pipeline only talks to Ollama on localhost, and the client
*refuses* any other host and any Ollama '-cloud' model. Those proxy to a remote server, and two were installed
on my machine. MIMIC outputs quote evidence, so their results folder is git-ignored. Only aggregate metrics leave."

**Show this:** [`llm.py`](../src/ccoder/llm.py) `DataUseViolation` · [test](../tests/test_rules_and_icd.py) `test_data_use_guard_refuses_off_machine_models` · [boundary diagram](ARCHITECTURE.md#6-data-boundary-physionet-dua)

---

## B. The agents

### Q4. Why multi-agent? Isn't one big prompt simpler?
**Say this:** "Each agent has a narrow job with a narrow output schema, which is what a 4B local model can do
reliably. The extractor only finds spans. The navigator only picks among options. The critic only answers one
yes/no question. Just as important is what's *not* an agent: the supervisor policy, the guideline engine and
the arbiter are plain code, because those decisions are written rules and must be reproducible. I'd describe
it as LLMs for reading, code for deciding."

**Show this:** [table of stages](ARCHITECTURE.md#1-the-whole-flow) · [`pipeline.py`](../src/ccoder/pipeline.py) `run`

**Follow-up traps:** *"Where does the agent loop live?"* → "In the repair loop: Engine → Critic → Arbiter, up
to two repair rounds. Each repair is typed (navigator / extractor / companion), so feedback goes to the agent
that can fix it, and there is a hard budget."

### Q5. How do you stop the model inventing codes?
**Say this:** "It never writes a code from memory. The navigator searches the Alphabetic Index for real entry
points, then the model answers through a JSON-schema enum of those exact codes plus NONE. Ollama constrains
decoding to the enum. Then it descends the tree one level at a time, again by enum, until it reaches a billable
leaf, and picks a 7th character from that category's own table. So every output exists in FY2027 by
construction. The worst case is a wrong real code, and that's what the critic and rules are for."

**Show this:** [`navigator.py`](../src/ccoder/agents/navigator.py) `_ask`, `navigate` · [sequence diagram](ARCHITECTURE.md#3-hierarchy-navigator-choose-never-recall)

**Follow-up traps:** *"What went wrong in practice?"* → "With numbered options and a 700-character excerpt,
qwen3:4b answered 'none of these fit' when J18.9 was option 3. Switching the answer to the code string and a
shorter excerpt fixed it. I tested three prompt formats on that exact case before changing the code."

### Q6. How do you handle negation, uncertainty and history?
**Say this:** "The LLM labels each finding, but a deterministic NegEx-style cue scan has the last word, and a
non-present label needs a cue word in the same sentence. Then the supervisor applies the official policy.
Negated is dismissed. Uncertain is coded as established for inpatients (Section II.H / III.C) and not coded for
outpatients (IV.H). History and family become Z codes, not the disease."

**Show this:** [`extractor.py`](../src/ccoder/agents/extractor.py) `CUES`, `cue_assertion` · [`supervisor.py`](../src/ccoder/agents/supervisor.py) `apply_policy` · tests `test_uncertain_inpatient_coded_but_outpatient_not`, `test_model_assertion_without_textual_cue_is_overridden`

**Follow-up traps:** *"NegEx false positives?"* → "Yes. 'History of Present Illness' matched 'history of' and
turned current diabetes into history. Found in a live run, fixed with a lookahead, and pinned with a test."

### Q7. What is the cascade gate, and how can it go wrong?
**Say this:** "It's the fast path. If the prior is ≥0.9 confident about a billable code *and* that code is grounded
in a finding's words, we skip navigation. It went wrong in a live run: the prior was confident about Z79.620
(immunosuppressive biologic) for 'long-term anticoagulant'. The overlap passed because ancestors leaked index
words to every child. Two fixes: ancestors now only contribute their description, and the gate takes a
second opinion. If the index finds a better-grounded code for this finding, it navigates instead."

**Show this:** [`supervisor.py`](../src/ccoder/agents/supervisor.py) `route` · [`icd.py`](../src/ccoder/icd.py) `terms`

---

## C. Rules, critic, arbiter

### Q8. Give an example of a combination rule.
**Say this:** "Hypertension plus CKD. Guideline I.C.9.a.2 presumes a causal link, so I10 + N18.4 must become
I12.9 + N18.4, and with stage 5 or ESRD it's I12.0. Add heart failure and it's I13.0 or I13.2, plus the I50 code.
Diabetes plus CKD becomes E11.22 and keeps the N18 stage. If the note says the CKD is *not related*, the rule
doesn't fire. All of this is code, each with its citation, because it isn't a judgement call."

**Show this:** [`rules.py`](../src/ccoder/rules.py) `_combinations` · `test_combination_codes`, `test_unrelated_documentation_blocks_the_combination`

### Q9. Why is the Arbiter deterministic?
**Say this:** "Because it's what an auditor reads. Given the same flags and critic verdict, it must make the same
decision with the same reason. An LLM arbiter would add a third opinion with no ground truth. The table is
small: invalid → repair navigator; missing companion → repair companion; critic found more detail → repair
navigator with that detail as feedback; unresolved after two rounds → human review."

**Show this:** [`arbiter.py`](../src/ccoder/arbiter.py) `decide` · [decision table](ARCHITECTURE.md#5-arbiter-decision-table-arbiterpy)

### Q10. When does the Critic run, and what does it ask?
**Say this:** "Only for codes the rules can't settle, so cost scales with doubt, not chart size. Each flag maps to one
narrow question. 'Unspecified' asks whether the note documents the missing detail. Excludes1 asks which of the
two the documentation supports. Symptom-with-diagnosis asks whether the symptom is integral, per I.B.5. The
critic never sets a code itself; it returns a verdict, and the arbiter acts on it."

**Show this:** [`critic.py`](../src/ccoder/agents/critic.py) · `test_integral_symptom_is_rejected_with_citation`

### Q11. What does the coverage check catch?
**Say this:** "Two kinds of misses. A finding the extractor found but that got no code, and a code the prior is
very confident about that no finding talks about, meaning the extractor probably skipped it. Either sends the chart
to human review. I had to tune it: the lexical prior raised noise like 'dyspnea' on a heart-failure chart, so
symptom codes are skipped when definitive diagnoses exist, and a prior code counts as explained if any
finding talks about it."

**Show this:** [`pipeline.py`](../src/ccoder/pipeline.py) `_coverage` · `test_finding_without_code_is_a_coverage_gap`

---

## D. Evaluation and production

### Q12. How do you evaluate it?
**Say this:** "Micro and macro P/R/F1 over admission code sets, like the MIMIC coding papers, at full-code and
3-character levels. The production metrics matter more: auto-finalize rate and the *precision of auto-finalized
charts*, since those skip the human. Also precision by path (rule, cascade, navigator), repairs, and LLM calls
and latency per agent. Separately, I run the rule engine on real human-coded MIMIC demo admissions to measure
how often it fires on accepted coding."

**Show this:** [`run_eval.py`](../evals/run_eval.py) · [`metrics.py`](../evals/metrics.py) · [`rules_on_mimic_demo.py`](../evals/rules_on_mimic_demo.py) · [results](../README.md#results)

**Follow-up traps:** *"Your synthetic F1 is high. So what?"* → "I wrote those notes, so they're an integration test
of guideline behaviour, not a benchmark. The real number comes from MIMIC-IV-Note, where published systems
get roughly 0.5–0.6 micro-F1 on full ICD-10 code sets. I'd expect this local-4B pipeline to be below a fine-tuned
classifier on recall, and I'd sell it on auto-finalize precision and explainability."

### Q13. What happened when you first ran it for real?
**Say this:** "The scripted tests all passed and the first live run was bad: 4+ minutes per note and wrong codes.
I traced each issue to a cause:
- Schema-constrained decoding had no output cap.
- Four parallel threads competed on a 16 GB laptop.
- The extractor listed fever, cough and lab values.
- 'History of Present Illness' triggered the history cue.
- The navigator chose 'none' over J18.9.
- The cascade was confident about the wrong Z79 code.

Each got a fix and a regression test. The full run then showed one chart auto-finalized with a wrong code
(a test order mapped to 'duplication of intestine'), so navigator codes now need the critic's confirmation.
Auto-finalize precision went from 0.75 to 1.00 and the auto rate from 25% to 10%. That's the trade I'd choose
in healthcare: a smaller fast lane, but nothing wrong goes through it. The first note went from 4/5 codes with 2 false gaps to exact. The lesson
is that offline tests prove the plumbing; only live runs show model behaviour."

### Q14. How would you put this in production?
**Say this:**
- "A GPU inference server inside the hospital network, with vLLM serving a larger open model such as a 30B
  Qwen. The navigator fan-out goes parallel (`CCODER_WORKERS`).
- The prior becomes a PLM-ICD model trained on the hospital's own coded history.
- Every chart writes its audit JSONL, so coders see evidence, path, rules and confidence per code.
- The auto-finalize threshold is set from measured precision on a held-out month, and only codes are
  auto-finalized, never charts with coverage gaps.
- Track the coder override rate per rule and per agent as the drift signal, and update for each October code set."

### Q15. What would you improve next?
**Say this:** "Four things. One: train the TF-IDF / PLM-ICD prior on MIMIC train, which makes both the cascade
and the coverage check much stronger. Two: principal diagnosis selection under Section II, which needs the
reason for admission, not just the first listed code. Three: map pre-FY2027 MIMIC gold codes forward with the
CMS GEMs before scoring. Four: calibrate the arbiter's confidence against measured precision, and report
review-queue size vs. precision as a curve."

### Q16. Do you use the inclusion / exclusion notes, or only a few hand-written rules?
**Say this:** "All of them are parsed from the CDC XML: 2,581 Excludes1, 1,092 Excludes2, 361 code-first,
793 use-additional-code, 326 code-also and 6,838 inclusion terms, inherited down the tree. How each is
enforced differs:
- Excludes1 is a conflict check over code ranges.
- Excludes2 is deliberately not enforced, because both codes may be reported together.
- Inclusion terms feed search and grounding.
- For use-additional-code I measured before deciding. A strict reading fails 115 of 123 human-coded MIMIC
  admissions, because most notes are 'if applicable' lists.

So mandatory pairs from the guidelines are hard rules, and the rest fire only when the concept is written in
the chart but not coded. That caught insulin and dialysis status the hand-written rules missed, with one false
alarm in 20 gold charts."

**Show this:** [`rules.py`](../src/ccoder/rules.py) `_companions`, `_documented_additional` · [`icd.py`](../src/ccoder/icd.py) `NOTE_KINDS`, `notes` · [`rules_on_mimic_demo.py`](../evals/rules_on_mimic_demo.py) · test `test_documented_additional_code_fires_only_when_concept_is_in_the_note`

**Follow-up traps:** *"What isn't covered?"* → "The chapter-specific guidelines: sepsis sequencing, pregnancy,
neoplasms, injury sequencing. Also principal-diagnosis selection under Section II. Those are the next rule layer."

### Q17. Does the LLM know how confident it is? Do you use that?
**Say this:** "Yes, I measure it rather than ask for it. Asking a model for a 0–100 confidence is badly
calibrated. Every agent decision here is a choice from a fixed enum, so I read the token log-probabilities,
drop the tokens the schema forbids, and renormalise over the allowed options. A code's confidence is the
probability of its path down the tree, times the critic's probability of 'supported'. Then I checked whether it
deserves trust. On this run ECE was 0.20: codes the 4B model was 99.6% sure of were right only 75% of the time.
So the confidence floor helps a bit (accepted precision 0.82 → 0.90), but the real fix is to calibrate on held-out
data and set the floor from a target precision."

**Show this:** [`confidence.py`](../src/ccoder/confidence.py) `option_probs` · [`arbiter.py`](../src/ccoder/arbiter.py) `model_confidence`, `MIN_CONF` · [`calibration.py`](../evals/calibration.py) · test `test_option_probs_renormalises_over_allowed_options_only`

**Follow-up traps:**
- *"Why not just use the logprob of the first token?"* → "Because Ollama reports probabilities before the
  schema mask. At position one the raw model wanted to write 'Okay' with p = 0.97. You have to restrict to the
  tokens that continue an allowed option, and handle options that share a prefix, like J18.9 and J15.7."
- *"Other methods?"* → "Self-consistency: sample k times and measure agreement. Semantic entropy for free text.
  P(True) from a verifier prompt. Conformal prediction to return a *set* of codes with a coverage guarantee. On
  this budget I'd spend self-consistency only on codes below the floor."
