# Interview Q&A: Governed Multi-Step Agent (τ²-bench)

[← back to project README](../README.md) · [Architecture diagrams](ARCHITECTURE.md)

Each answer has **Say this** (30–60 seconds out loud), **Show this** (the exact code), and **Follow-up traps**.
Practise by opening the code link, running `make test demo`, then giving the answer without notes.

---

## A. The benchmark

### Q1. What is τ-bench / τ²-bench, and why use it instead of your own test set?
**Say this:** "τ-bench is Sierra's benchmark for tool-using agents in customer service. τ² is version 2. Each
domain (airline, retail, telecom) has a written policy, API tools and a real database. An LLM plays the
customer and follows a hidden scenario. My agent has to talk to them, follow the policy and call tools. Scoring is
outcome-based: after the conversation the final database must equal the database the expert's gold actions
produce, and the agent must have said the required facts. So it tests what production cares about: did the
right thing happen in the system, and did nothing wrong happen. I used the official 50-task subsets and τ²'s own
runner and evaluator, so my numbers mean the same thing as everyone else's."

**Show this:** [`bench.py`](../src/govagent/bench.py) runs τ²'s own CLI · [`tau2_plugin.py`](../src/govagent/tau2_plugin.py) ·
[diagram](ARCHITECTURE.md#1-the-system-who-talks-to-whom)

**Follow-up traps:** *"What's special about telecom?"* → "Dual control. The customer also has tools on their
simulated phone: toggling airplane mode, rebooting, making a payment. The agent has to diagnose and *guide*
the customer, not just call APIs itself. Telecom is scored with environment assertions, not a DB diff."

### Q2. What is pass^k and why does it matter more than accuracy?
**Say this:** "pass^k is the probability that **all k** independent trials of the same task succeed. pass^1 is
the ordinary success rate. pass^4 punishes an agent that solves a task on one run and fails it on the next. In
customer service, that inconsistency is the real failure mode: you cannot ship an agent that refunds correctly
70% of the time. τ-bench showed pass^k falling sharply as k grows, even for strong models. I compute it with τ²'s own
estimator, per domain, together with an unauthorized-write rate."

**Show this:** [`evals/analyze.py`](../evals/analyze.py) (uses `tau2.metrics.agent_metrics.pass_hat_k`)

**Follow-up traps:** *"How do you raise pass^k?"* → "Take decisions out of sampling. Deterministic rules for
what must never happen (the gate), lower variance in the prompt, and higher effort only where the trace shows the
model is unsure."

### Q3. Did you change the benchmark in any way?
**Say this:** "No. τ² is pinned to a commit and cloned unchanged. The agent registers through τ²'s public
registry. The one subtle point: benchmark mode runs simulations in worker subprocesses, so a registration done
in the parent process does not exist there. I install a one-line `.pth` hook that registers the agent when
`tau2.registry` is imported in any process. The agent never sees gold actions. They are used only after the
run, in analysis."

**Show this:** [`_autoload.py`](../src/govagent/_autoload.py) · [`install_hook.py`](../src/govagent/install_hook.py) ·
[`Makefile` setup](../Makefile)

---

## B. The agent loop (Step 1: multi-turn reasoning / tool calling)

### Q4. Walk me through one turn of your agent.
**Say this:** "τ²'s orchestrator calls me with either a customer message or the result of my last tool call. I
append it to the conversation in Claude's native format and call Claude with adaptive thinking. If Claude replies
in text, the turn ends and the text goes to the customer. If it proposes a tool call, I validate the arguments
against the tool's schema. If it's a read, I hand it back to the orchestrator, which runs it on the real database. If
it's a write, it goes through the sign-off gate first. If the gate blocks it, the call never leaves the agent: I add
an error tool_result with the reasons, and Claude re-plans in the same turn. A budget stops it from looping."

**Show this:** [`_react_loop`](../src/govagent/agent.py#L141-L192) · [diagram](ARCHITECTURE.md#2-one-agent-turn-the-react-loop-with-a-gate-inside)

**Follow-up traps:** *"Is this really ReAct?"* → "ReAct is interleaving reasoning and acting with observations
fed back. Here the reasoning is Claude's adaptive thinking, the action is one tool call, and the observation is
the tool_result. The original ReAct paper used plain-text 'Thought/Action' prompting. Native tool use plus
thinking is the modern version of the same loop."

### Q5. Why do you allow only one tool call at a time?
**Say this:** "Two reasons. The airline policy says it literally: one tool call at a time. And governance:
if the model fires a lookup and a cancellation in parallel, the cancellation is decided before the lookup it
depends on has returned. So I set `disable_parallel_tool_use`. If a model ever returns extra calls anyway, I
answer each one with an error, so the history stays valid."

**Show this:** [`tool_choice`](../src/govagent/agent.py#L219) · [extra-call guard](../src/govagent/agent.py#L163-L166)

**Follow-up traps:** *"Why not force `tool_choice: any`?"* → "On Opus 5.5 a forced tool_choice is rejected (400).
`auto` is also right here: half the turns *should* be text to the customer."

### Q6. How do you manage state across a long conversation?
**Say this:** "The state is the Claude-format history, and I only ever append to it. Thinking blocks go back
exactly as returned. That matters for two reasons: preserved thinking needs unchanged blocks, and prompt caching
needs a stable prefix. The policy and tool definitions are about 5–10k tokens and the same on every call, so I
put `cache_control` on the request and log cache-read tokens on every step span. All tool results go back in one
user message, and the roles strictly alternate. A test checks every request for both."

**Show this:** [`_append_user`](../src/govagent/agent.py#L306-L311) · [`cache_control`](../src/govagent/agent.py#L220) ·
[test](../tests/test_e2e_tau2.py) (`test_request_shape_matches_policy_and_api_rules`)

**Follow-up traps:** *"What did that test catch?"* → "A real bug. τ² seeds the conversation with the agent's own
greeting, so my first request started with an assistant turn. Now the harness opens with a marked user turn, and
the gate ignores harness text." ([fix](../src/govagent/agent.py#L113-L118))

### Q7. How do you handle failure modes from the model: refusals, empty replies, loops, bad arguments?
**Say this:** "Each one has an explicit branch. I check `stop_reason` before reading content. A refusal gives a safe
fallback reply, and server-side refusal fallbacks are on, so most never reach me. An empty reply gets a harness
nudge. Bad arguments come back as an error tool_result naming the bad field, so the model fixes them. Loops are
bounded: at most 6 model calls per turn, and after 3 gate blocks I call the model with `tool_choice: none` so it
has to explain itself to the customer. API errors are retried by the SDK and recorded on the span."

**Show this:** [refusal](../src/govagent/agent.py#L149-L150) · [budget](../src/govagent/agent.py#L188-L192) ·
[`validate_args`](../src/govagent/tools.py#L36-L44) · [config](../src/govagent/config.py)

### Q8. Why did you write your own loop instead of using LangGraph, the Tool Runner or Managed Agents?
**Say this:** "Three constraints. First, I need to stop *between* 'the model proposes a write' and 'the write runs'
to do a policy check and a human sign-off. Anthropic's own docs recommend the manual loop for approval gates and
custom logging. Second, τ²'s orchestrator owns tool execution, so my agent must return a tool call rather than run
it. Third, I wanted every step traced the same way. It's about 300 lines and I can explain every one. In
production I'd still consider a framework for durable execution, but the gate and the tracing would stay
mine."

---

## C. Governance (Step 3: HITL sign-off gates)

### Q9. What does your sign-off gate do?
**Say this:** "Every write call goes through it before execution. First, it rebuilds the evidence from the
trajectory: the latest version of every reservation, order, bill and line that earlier tool calls returned.
Second, it runs checks: did the customer explicitly say yes to *this* action, and does each domain rule hold?
Examples: basic economy can't change flights, a cancel needs one of four eligibility reasons, only pending orders
can be modified, a payment request only for an overdue bill. Any failed check blocks, with rule IDs. If all pass,
risk decides the approver: routine writes are auto-approved, while cancellations, bookings and payment requests go
to a human. Every decision is written to an audit log with the trace ID."

**Show this:** [`Gate.review`](../src/govagent/governance/gate.py#L158-L184) ·
[`air_cancel`](../src/govagent/governance/rules.py#L121-L147) · [diagram](ARCHITECTURE.md#3-the-sign-off-gate)

**Follow-up traps:** *"Isn't that just hard-coding the policy? Why use an LLM at all?"* → "The LLM does the
part that needs language: understanding the customer, choosing what to look up, explaining. The gate does the part
that must never be probabilistic: whether money moves. Same pattern as an LLM drafting a wire transfer and a
deterministic system checking limits before it's sent."

### Q10. Why does the gate rely only on evidence in the trajectory instead of querying the database?
**Say this:** "Three reasons. It's explainable: every approval cites something the agent actually saw.
It's honest: if the gate quietly looked things up, it would hide an agent that skipped its lookups, and the
policy requires those lookups anyway. And it's auditable: a reviewer can replay the decision from the trace alone.
Missing evidence is a recoverable block: 'call get_reservation_details first'."

**Show this:** [`build_evidence`](../src/govagent/governance/trajectory.py#L105-L124) ·
[missing-evidence block](../src/govagent/governance/rules.py#L113-L118)

### Q11. How do you detect "explicit confirmation" robustly?
**Say this:** "Three conditions. The customer's latest message is affirmative and not negated ('yes' passes;
'yes but don't do it yet' does not). The agent's message just before it named this action's identifiers. And
that confirmation hasn't already been used up by another write. The third one stops a common exploit: the customer
says yes to cancelling order A, then the agent cancels A and B. It's a heuristic, so for high-risk actions
the human approver is the backstop, and in production I'd make the proposal a structured object the customer UI
confirms."

**Show this:** [`check_confirmation`](../src/govagent/governance/rules.py#L72-L92) ·
[tests](../tests/test_gate_rules.py) (`test_affirmative_detection`, `test_confirmation_cannot_be_reused_for_a_different_action`)

### Q12. What happens when the gate blocks a call: does the customer see an error?
**Say this:** "No. The call never reaches the system and never reaches the customer. The model gets an error
tool_result: 'ACTION NOT EXECUTED', each failed rule with its reason, and what to do next. Then it re-plans in
the same turn. In task 19 the model tried to move a basic-economy flight. The gate blocked it with two rules, and
the model told the customer it can't be modified and offered the insured cancellation. That's the gold outcome."

**Show this:** [`feedback_for_model`](../src/govagent/governance/gate.py#L49-L60) ·
[real trace](../results/demo_traces/task19_trace.txt)

### Q13. How do you roll out a new rule without breaking production?
**Say this:** "Shadow mode. The gate evaluates and logs `would_block` but never blocks. I run it on live traffic
and look at what it *would* have blocked: if those are real violations, it's ready; if they're legitimate actions,
the rule is too strict. Then switch to enforce. The audit log is the evidence for that decision. Offline, the gold
replay does the same job: any legitimate write the gate blocks is a false block."

**Show this:** [shadow branch](../src/govagent/governance/gate.py#L176-L178) ·
[test](../tests/test_e2e_tau2.py) (`test_task1_shadow_mode_logs_but_does_not_block`)

### Q14. How did you measure the gate itself?
**Say this:** "Both sides of the confusion matrix, offline, on all 2,449 tasks. For false blocks, I replay every
task's gold trajectory in the real environment, with the lookups a careful agent would make, and check that every
gold write passes. Result: 1 false block in 2,479. For catches, I mutate each gold write into a known violation
(remove a bag, cancel for a disallowed reason, refuel 5 GB, a card not on file, a different product) and check that
it's blocked: 3,743 of 3,743. I'm careful how I present that 100%: the mutations come from the same rules, so it
proves the rules are wired correctly, not that the gate catches every live mistake. The live number is the
unauthorized-write rate with the gate on versus off."

**Show this:** [`gate_replay.py`](../evals/gate_replay.py) · [results](../results/gate_replay_full.json)

**Follow-up traps:** *"Tell me about the one false block."* → "Airline task 39. Gold cancels an insured economy
ticket booked more than 24 hours earlier, and the customer's reason is 'to give my seat to someone'. The policy
says insurance covers health or weather. I kept the rule strict and documented it. On a benchmark that costs
one task. In production I'd rather escalate that to a human than refund outside policy."

### Q15. Where should the human be in the loop, and how do you stop approval fatigue?
**Say this:** "Not on everything. If people approve 500 address changes a day, they stop reading. I route by
risk: irreversible or money-moving actions (cancel, book, refund, payment request, anything above an amount
threshold) go to a human. Routine ones go to auto-approval, but only after the deterministic rules pass. The human
sees the action, every check result and the evidence, so they approve with context. The approver is an
interface: a terminal prompt in the demo, a review queue or Slack button in production."

**Show this:** [`RiskBasedApprover`](../src/govagent/governance/gate.py#L97-L105) · [`HIGH_RISK`](../src/govagent/governance/rules.py#L400) ·
`make chat` (you are the supervisor)

---

## D. Observability (Step 2: step-level tracing)

### Q16. What do you trace, and why OpenTelemetry?
**Say this:** "The span tree is session → turn → step → gate → tool result. A step span has the action, stop
reason, latency, input / output / cache tokens, cost and the thinking summary. A gate span has every check and the
decision. A tool span has the result and the round-trip time. OpenTelemetry because it's vendor-neutral: the same
spans go to a local JSONL file and to Jaeger, Phoenix or Langfuse through OTLP. The Anthropic SDK emits its own
spans, which nest under mine automatically. The audit log stores the trace ID, so you can go from 'why was this
refund approved' to the reasoning that led to it."

**Show this:** [`otel.py`](../src/govagent/tracing/otel.py) · [step attributes](../src/govagent/agent.py#L238-L267) ·
[diagram](ARCHITECTURE.md#4-observability-the-span-tree-for-one-task)

### Q17. How do you debug a failed trajectory?
**Say this:** "Start from the failure taxonomy: DB mismatch, required info missed, max steps, NL assertion. Then
open that task's trace tree. A gate span with `allowed=false` shows the call I stopped and why. Several step
spans in one turn mean the model is stuck re-planning. A tool span with `error=true` means the environment
rejected a call. The reasoning summary on the step before a bad action usually shows the wrong belief, for
example 'the user said the rep approved it'."

**Show this:** [`view.py`](../src/govagent/tracing/view.py) · [`failure_reason`](../evals/analyze.py) ·
`make trace RUN=... TASK=19`

**Follow-up traps:** *"Do you log the raw chain of thought?"* → "No. The API returns a *summary* of the
reasoning (`display: summarized`), never the raw chain. It's useful for debugging. `trace_content=false` turns off
all content capture when there's PII."

---

## E. Evaluation, cost and production

### Q18. How do you test an LLM agent without spending money on every commit?
**Say this:** "Split the harness from the model. The e2e tests run real τ² tasks (real database, tools,
orchestrator and evaluator) with a scripted model and a scripted customer. They check the reward, the gate
decisions, the shape of every API request and the trace tree. The same scripted model scores 1.0 with the gate and
0.0 without it: an ablation that runs in CI in 4 seconds. Live runs are for measuring the model, not for testing
the plumbing."

**Show this:** [`tests/test_e2e_tau2.py`](../tests/test_e2e_tau2.py) · [`tests/fakes.py`](../tests/fakes.py)

### Q19. What does it cost, and how would you reduce it?
**Say this:** "Cost is on every span, from usage times the price table, so it's measured per task, not guessed.
The levers, in order: caching first (policy plus tools is a large stable prefix; cache reads are 1/20 of the input
price on Opus 5.5); then effort (start at medium and raise it only on domains where pass^k improves); then model
choice. I judge cost per *solved* task, because a cheaper run that fails more is not cheaper."

**Show this:** [`cost_usd`](../src/govagent/config.py) · [step cost attributes](../src/govagent/agent.py#L238-L267)

### Q20. What would you change to put this in production?
**Say this:** "Five things. Durable state: persist the conversation and pending approvals so a sign-off can take
an hour without losing the session. An approval service with SLAs, reviewer identity and four-eyes approval for
large amounts. Idempotency keys on writes, so a retry can't refund twice. Policy-as-data, so compliance can change a
threshold without a deploy, with shadow mode for every change. And online evals: sample live conversations, judge
them, and alert when pass^k or the false-block rate drifts."

### Q21. What did you get wrong along the way?
**Say this:** "Three things, all caught by tests. The greeting bug: the first request started with an assistant
turn. Shared global tracer state between tests: the first test's trace file won, so I link audit records to traces
by trace ID instead of guessing. And my first health-reason regex missed 'unwell', which is the exact word in task 19.
I found that by reading the real task's scenario before writing its test, which is why tests run on real benchmark tasks, not made-up ones."
