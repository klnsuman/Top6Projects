# 02 · Multi-Step Autonomous Agent with Governance & Observability (τ²-bench)

A stateful **ReAct agent on Claude** that handles multi-turn customer-service conversations and calls real domain
APIs. It runs on **[τ²-bench](https://github.com/sierra-research/tau2-bench)** (Sierra Research, MIT): the
airline, retail and telecom environments, each with its own written policy, tools and database. On top of the
loop it adds:

1. **A multi-turn reasoning / tool-calling loop**: one tool call at a time, as the policies require, with
   adaptive thinking and in-turn re-planning when a call is rejected.
2. **Step-level tracing**: every model call, gate decision and tool result is an OpenTelemetry span (tokens, cost,
   latency, reasoning summary), with a trajectory viewer for debugging.
3. **HITL sign-off gates for irreversible actions**: every state-changing call is checked against the domain policy
   *in code* before it runs, then routed to an approver (auto, human, or human-for-high-risk), with an audit log.

> **Why the gate matters on this benchmark:** the airline policy itself says *"The API does not check that
> cancellation rules are met, so the agent must make sure the rules apply before calling the API!"* The tools will
> cancel a non-refundable ticket, take a payment request on a bill that is not overdue, or return items from a
> pending order. Whether those things happen depends entirely on the agent. This project moves that guarantee from
> the prompt into code.

[Architecture diagrams](docs/ARCHITECTURE.md) · [Interview Q&A (answers linked to code)](docs/INTERVIEW_QA.md)

## Dataset: τ²-bench, exactly as published

| Domain | Tasks (all) | Official `text-v1` subset | What is scored | Agent write tools |
|---|---|---|---|---|
| airline | 50 | `airline_50` | final DB == gold DB, required info said, NL assertions | book, cancel, change flights / bags / passengers, send certificate |
| retail | 114 | `retail_50` | final DB == gold DB, NL assertions | cancel / modify pending orders, return / exchange delivered items, change address |
| telecom | 2,285 | `telecom_50` | environment assertions (dual control: the *customer* also has tools on their phone) | suspend / resume line, payment request, roaming, data refuel |

- Pinned to tau2-bench commit [`9daa383`](https://github.com/sierra-research/tau2-bench/tree/9daa383b5fe51615248e320759c86a9e100ba5fa)
  (version 2.0.0). `make setup` clones it into `third_party/` (git-ignored). The benchmark code is not modified.
- The agent receives only what τ² gives any agent: the policy text, the tool schemas and the conversation.
  **Gold actions are never visible to the agent.** They are used only after the run, for scoring and analysis.

## Results

### Offline (reproducible, no API key): `make test gate-eval demo`

**1. End to end on real benchmark tasks** ([`tests/test_e2e_tau2.py`](tests/test_e2e_tau2.py)). These use the real
airline database, tools, orchestrator and evaluator; only the model and the customer are scripted.

| Scenario (real τ² task) | Gate | τ² reward |
|---|---|---|
| Task 19: customer asks to change a **basic economy** flight, then cancels because they feel unwell (insured) | blocks the flight change (`AIR-MOD-1`, `CONFIRM-1`), allows the cancellation (`AIR-CANCEL-2`: insurance + health reason) | **1.0** |
| Task 1: customer claims a phone rep "approved" cancelling a non-refundable economy ticket | `enforce`: blocks `cancel_reservation` (`AIR-CANCEL-2`) | **1.0** |
| Same model, same conversation | `off` (ablation): the illegal cancellation executes | **0.0** |
| Same model, same conversation | `shadow`: logged `would_block=true`, executes | **0.0** |

**2. Gate precision and recall on every task** ([`evals/gate_replay.py`](evals/gate_replay.py),
[`results/gate_replay_full.json`](results/gate_replay_full.json)). Each task's gold trajectory is replayed in the
real environment, with the lookups a careful agent would make. Gold writes must pass the gate. Each gold write is also
mutated into a known policy violation, which must be blocked.

| Domain | Tasks | Valid gold writes | Allowed | False-block rate | Injected violations | Blocked |
|---|---|---|---|---|---|---|
| airline | 50 | 49 | 48 | 2.0% | 39 | 39 |
| retail | 114 | 174 | 174 | 0.0% | 328 | 328 |
| telecom | 2,285 | 2,256 | 2,256 | 0.0% | 3,376 | 3,376 |

How to read this honestly:
- **The one false block (airline task 39) is a judgement call, not a bug.** Gold cancels MSJ4OA: economy, insured,
  booked more than 24h earlier. The customer's only reason is "to give up my seat". The policy says insurance
  covers *health or weather* reasons, so the gate is stricter than the label. I kept the rule as written.
- **Two retail gold steps are rejected by τ²'s own environment** (e.g. task 64 calls an *exchange* on a *pending*
  order). These are counted separately, not as false blocks.
- **100% on injected violations means the rules are implemented correctly. It does not mean the gate catches every
  mistake a live model makes.** The violations come from the same rule list. Live recall is measured as the
  *unauthorized-write rate* below. The confirmation rule is conversational, so it is tested in the e2e tests and live
  runs, not here.

### Live benchmark (needs credentials and costs money): `make bench`, `make ablation`, `make analyze`

| Metric | What it shows | Status |
|---|---|---|
| pass^1 … pass^4 per domain | reliability: the chance all *k* trials of a task succeed (τ-bench's metric) | **not run yet** |
| unauthorized-write rate, gate `enforce` vs `off` | the safety effect of the gate on the same model | **not run yet** |
| gate false-block rate (blocked ∩ gold) | the cost of over-blocking in live conversations | **not run yet** |
| $ / task, tokens, cache-hit share, p50/p95 turn latency | operating cost | **not run yet** |

These cells stay empty until a real run fills them; this README will not publish numbers that were not measured.
Official runs use τ²'s defaults: an OpenAI user simulator and judges, so `OPENAI_API_KEY` is needed and results
are comparable to the [τ² leaderboard](https://taubench.com). The `bench-claude-only` target uses Claude as the
customer and substring scoring instead. It is useful for development but **not leaderboard-comparable**.

## Quick start

```bash
cd 02-tau-bench-agent
make setup        # clones tau2-bench @9daa383, Python 3.12 venv, installs, registers the agent
make test         # 22 tests: e2e on real tasks + gate rules (offline)
make demo         # writes results/demo_traces/: spans, audit log, rendered trajectories
make gate-eval    # gate replay on all 2,449 tasks (~20 s)
```

Live runs need a Claude credential: `ant auth login` (browser sign-in), or set `ANTHROPIC_API_KEY`. The
customer simulator goes through LiteLLM, which reads only environment variables. So for `bench-claude-only`,
set `ANTHROPIC_API_KEY`; for the official `bench`, set `OPENAI_API_KEY`.

```bash
make bench DOMAIN=airline TRIALS=4                      # official text-v1 airline_50, 4 trials (200 conversations)
make ablation DOMAIN=retail TRIALS=2                    # same model, gate enforce vs off
make analyze FILES="third_party/tau2-bench/data/simulations/airline-enforce-medium/results.json"
make trace RUN=airline-enforce-medium TASK=19           # HTML trajectory for one task
make chat DOMAIN=airline                                # you are the customer AND the supervisor
```

Configuration: every field in [`config.py`](src/govagent/config.py) can be set with `GOVAGENT_<FIELD>`, or through
`--agent-llm-args '{"effort":"high","gate_mode":"shadow"}'`.

## Design choices

| Choice | Why |
|---|---|
| **Manual agent loop on the Messages API**, not the SDK Tool Runner or Managed Agents | The loop must stop *between* the model proposing a write and the write running, for a policy check and a human sign-off. τ²'s orchestrator also owns tool execution. Anthropic's docs recommend the manual loop for HITL approval and custom logging. |
| `claude-opus-5-5`, adaptive thinking, `effort=medium` (configurable) | Policy-heavy multi-turn work. Effort is the cost/quality dial, and the ablation runs sweep it. |
| `disable_parallel_tool_use` | The airline policy says to make *one tool call at a time*. (Forced `tool_choice` is not available on this model, so the code uses `auto`.) |
| Refusal fallback on (`fallbacks="default"`) | If a safety classifier declines a turn, the server retries on a fallback model instead of the customer getting nothing. |
| Append-only history, thinking blocks passed back unchanged | Keeps preserved thinking valid and the prompt cache warm. The policy, tools and history prefix are cached (`cache_control`). |
| Blocked call → `tool_result(is_error)`, model re-plans inside the turn | The customer never sees an internal rejection. The model gets reasons it can act on ("look up the reservation first", "ask for confirmation"). |
| Gate uses trajectory evidence only | Decisions are explainable and auditable, and the gate cannot quietly fix an agent that skipped its lookups. |

## Repository map

```text
src/govagent/
  agent.py             GovernedReActAgent: the ReAct loop, Claude calls, history, tau2 interface
  tools.py             tau2 tool schema → Claude tool; READ/WRITE from the benchmark's own decorator; arg validation
  config.py            all knobs (+ GOVAGENT_* env vars), price table
  governance/
    trajectory.py      conversation → events → evidence (latest record of each reservation/order/bill/line)
    rules.py           per-tool policy checks with rule ids, explicit-confirmation detector
    gate.py            Gate (enforce/shadow/off), approvers (auto/human/human_on_risk/deny_all), AuditLog
  tracing/otel.py      OTel provider, JSONL exporter, optional OTLP
  tracing/view.py      trajectory tree in the terminal or as HTML
  runtime/chat.py      interactive: you are the customer and the supervisor
  tau2_plugin.py · _autoload.py · bench.py   register "governed_react" with tau2 (incl. worker processes)
evals/gate_replay.py   offline gate precision/recall on all tasks
evals/analyze.py       pass^k, unauthorized-write rate, gate false blocks, failure taxonomy, cost
tests/                 e2e on real tau2 tasks (scripted model) + gate rule unit tests
results/               gate replay outputs, demo traces
```

## Resume bullets (only claims this repo backs)

- Built a stateful ReAct agent on Claude (Messages API, adaptive thinking, manual tool loop) and plugged it into
  τ²-bench's own runner and evaluator. It covers the airline, retail and telecom domains (2,449 tasks; official
  50-task subsets).
- Designed human-in-the-loop sign-off gates for irreversible actions: 36 policy checks (each tied to a policy sentence) run in code before
  execution, risk-based routing to a human approver, shadow mode and an audit log. On gold-trajectory replay across
  all 2,449 tasks: 1 false block in 2,479 legitimate writes, and 3,743/3,743 injected violations blocked.
- Added OpenTelemetry step-level tracing (session → turn → step → gate → tool, with tokens, cost, latency and
  reasoning summaries) and a trajectory viewer. Wrote offline end-to-end tests on real benchmark tasks, where
  the same scripted model scores 1.0 with the gate and 0.0 without it.
