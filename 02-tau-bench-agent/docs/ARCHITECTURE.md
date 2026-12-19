# Architecture: Governed Multi-Step Agent on τ²-bench

[← back to project README](../README.md) · [Interview Q&A](INTERVIEW_QA.md)

## 1. The system: who talks to whom

τ²-bench is a **simulation harness**. An LLM plays the customer, following a hidden scenario. The agent talks to the
customer and calls the domain's API tools. A **real database** (airline reservations, retail orders, telecom
lines/bills) changes when write tools run. After the conversation, the evaluator compares the final database
with the database the gold actions produce, and checks required statements and assertions.

```mermaid
flowchart LR
    subgraph tau2["τ²-bench (unchanged, pinned commit)"]
        US["User simulator<br/>(LLM + hidden task scenario)"]
        ORCH["Orchestrator<br/>half-duplex turn taking"]
        ENV[("Domain environment<br/>tools + database<br/>airline / retail / telecom")]
        EVAL["Evaluator<br/>DB hash vs gold · communicate · NL assertions"]
    end
    subgraph ours["govagent (this project)"]
        AG["GovernedReActAgent<br/>HalfDuplexAgent"]
        GATE["Sign-off gate<br/>policy rules + approver"]
        OTEL["OpenTelemetry tracer<br/>spans → JSONL / OTLP"]
        AUD[("audit.jsonl")]
    end
    CLAUDE["Claude Messages API<br/>claude-opus-5-5<br/>adaptive thinking"]

    US <-->|text| ORCH
    ORCH <-->|"UserMessage / ToolMessage<br/>AssistantMessage(text | 1 tool call)"| AG
    ORCH -->|executes allowed tool calls| ENV
    AG <-->|messages.create| CLAUDE
    AG -->|every WRITE call| GATE
    GATE --> AUD
    AG -.spans.-> OTEL
    GATE -.spans.-> OTEL
    ORCH -->|final trajectory| EVAL
    ENV -->|final DB| EVAL
```

The agent plugs into τ²'s own registry, so **τ²'s own runner, task subsets and evaluator score it**. Nothing in
the benchmark is changed. Code: [`create_governed_agent`](../src/govagent/agent.py#L322),
[`tau2_plugin.py`](../src/govagent/tau2_plugin.py), [`_autoload.py`](../src/govagent/_autoload.py).

## 2. One agent turn: the ReAct loop with a gate inside

One call from the orchestrator is one **turn**. Inside a turn the agent may call Claude several times
(**steps**). Read calls leave the turn at once. A blocked write never leaves it: Claude sees why and re-plans.

```mermaid
flowchart TD
    IN["Orchestrator hands over:<br/>customer text, or the result of the last tool call"] --> APPEND["Append to Claude-format history<br/>(append-only; tool_result blocks in one user turn)"]
    APPEND --> CALL["Claude: reason (adaptive thinking) then act<br/>tool_choice=auto, disable_parallel_tool_use"]
    CALL --> SR{stop_reason?}
    SR -->|refusal| FB["Safe fallback reply"] --> OUTT
    SR -->|end_turn| TXT{"text?"}
    TXT -->|yes| OUTT["Return AssistantMessage(text)<br/>turn ends"]
    TXT -->|empty| NUDGE["harness nudge"] --> CALL
    SR -->|tool_use| VAL{"args valid?<br/>(pydantic schema)"}
    VAL -->|no| ERR1["tool_result is_error:<br/>fix the arguments"] --> CALL
    VAL -->|yes| KIND{"READ or WRITE?<br/>(τ² tool type)"}
    KIND -->|READ / GENERIC| OUTC["Return AssistantMessage(tool call)<br/>orchestrator runs it on the real DB"]
    KIND -->|WRITE| GATE{"Sign-off gate"}
    GATE -->|allow| OUTC
    GATE -->|block / reject| ERR2["tool_result is_error:<br/>ACTION NOT EXECUTED + rule ids + what to do"] --> BUD{"budget left?"}
    BUD -->|yes| CALL
    BUD -->|"no (3 blocks or 6 steps)"| FORCE["Call Claude with tool_choice=none<br/>to reply to the customer"] --> OUTT
```

Code: [`_react_loop`](../src/govagent/agent.py#L141-L192) ·
[`_call_model`](../src/govagent/agent.py#L213-L274) · [`_ingest`](../src/govagent/agent.py#L276-L304).

## 3. The sign-off gate

```mermaid
flowchart LR
    W["Proposed WRITE<br/>tool + args"] --> EV["Rebuild evidence from the trajectory:<br/>records returned by earlier tool calls<br/>(reservations, profile, orders, bills, lines)"]
    EV --> C1["Explicit confirmation?<br/>last customer message says yes,<br/>and the agent's proposal named this action"]
    EV --> C2["Domain policy rules<br/>e.g. AIR-CANCEL-2, RET-STATUS-1,<br/>TEL-BILL-1, payment on file"]
    C1 --> ANY{"any blocking<br/>check failed?"}
    C2 --> ANY
    ANY -->|yes| DENY["BLOCK (stage=policy)<br/>reasons go back to the model"]
    ANY -->|no| RISK{"risk?"}
    RISK -->|"high: cancel, book, refund,<br/>payment request, amount over threshold"| HUMAN["Approver: human / human_on_risk<br/>terminal prompt, or queue / Slack in production"]
    RISK -->|medium| AUTO["Approver: auto"]
    HUMAN -->|approve| ALLOW["ALLOW → executes"]
    HUMAN -->|reject| DENY2["BLOCK (stage=approver)"]
    AUTO --> ALLOW
    DENY & DENY2 & ALLOW --> LOG[("audit.jsonl<br/>args hash, checks, decision, trace_id")]
```

- **The gate trusts only evidence in the trajectory.** It never quietly reads the database. If the agent did
  not look up the reservation, the call is blocked with "look it up first", and the policy expects that lookup anyway.
  This also makes every decision explainable after the fact.
- **Modes:** `enforce` (default), `shadow` (decide and log, never block; use it to roll out a new rule safely),
  `off` (ablation baseline).
- Code: [`Gate.review`](../src/govagent/governance/gate.py#L158-L184) ·
  [`rules.py`](../src/govagent/governance/rules.py) · [`trajectory.py`](../src/govagent/governance/trajectory.py#L105-L124)

## 4. Observability: the span tree for one task

```mermaid
flowchart TD
    S["agent.session<br/>task.id, domain, model, effort, gate.mode<br/>stats.* (calls, writes allowed/blocked, cost, tokens)"]
    S --> T1["agent.turn 1<br/>input.kind → output.kind"]
    S --> T2["agent.turn 2 …"]
    T1 --> ST["agent.step<br/>action, stop_reason, latency, tokens, cache reads, $<br/>reasoning.summary, tool.args"]
    ST --> SDK["anthropic.messages.create<br/>(SDK's own span; request id, usage)"]
    T1 --> G["governance.gate<br/>allowed, stage, approver, risk, checks[]"]
    T2 --> O["tool.observe<br/>tool.name, kind, error, round-trip ms, result"]
```

Spans go to `traces/<run>.spans.jsonl` always, and to any OTLP backend (Jaeger, Phoenix, Langfuse, Honeycomb)
when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. The audit record carries the `trace_id`, so a reviewer can go from a
decision to the full reasoning that led to it. Code: [`otel.py`](../src/govagent/tracing/otel.py) ·
[`view.py`](../src/govagent/tracing/view.py) · real example: [`task19_trace.txt`](../results/demo_traces/task19_trace.txt).

## 5. Evaluation

```mermaid
flowchart LR
    subgraph offline["Offline · no API key"]
        E2E["tests/test_e2e_tau2.py<br/>real tasks 19 & 1, real DB + evaluator,<br/>scripted model"]
        GR["evals/gate_replay.py<br/>2,449 tasks: gold writes must pass,<br/>3,743 injected violations must be blocked"]
    end
    subgraph live["Live · Claude + user simulator"]
        RUN["tau2 run --benchmark text<br/>airline_50 / retail_50 / telecom_50<br/>× k trials"] --> RES[("results json")]
        RES --> AN["evals/analyze.py<br/>pass^k · unauthorized-write rate ·<br/>gate false blocks · failure taxonomy · $/task"]
        ABL["ablation: same model, gate enforce vs off"] --> AN
    end
```
