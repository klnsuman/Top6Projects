# Governed ReAct agent on tau2-bench. Python 3.12 (tau2 requires >=3.12,<3.14).
TAU2_REPO   := https://github.com/sierra-research/tau2-bench.git
TAU2_COMMIT := 9daa383b5fe51615248e320759c86a9e100ba5fa
PY          := .venv/bin/python
MODEL       ?= claude-opus-5-5
USER_MODEL  ?= gpt-5.5
DOMAIN      ?= airline
TRIALS      ?= 4
EFFORT      ?= medium
GATE        ?= enforce
RUN         ?= $(DOMAIN)-$(GATE)-$(EFFORT)

setup:   ## clone tau2-bench at the pinned commit, create the venv, install, register the agent for worker processes
	test -d third_party/tau2-bench || git clone $(TAU2_REPO) third_party/tau2-bench
	cd third_party/tau2-bench && git fetch -q origin $(TAU2_COMMIT) && git checkout -q $(TAU2_COMMIT)
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e third_party/tau2-bench -e . pytest
	$(PY) -m govagent.install_hook

test:    ## offline: real tau2 tasks + scripted model, no API key
	ANTHROPIC_API_KEY=offline $(PY) -m pytest -q

demo:    ## offline: run airline tasks 19 and 1, write spans + audit log, render the trajectory
	$(PY) -m examples.offline_demo

gate-eval:   ## offline: gate false-block rate on gold trajectories + recall on injected violations (all 2,449 tasks)
	$(PY) -m evals.gate_replay --full --out results/gate_replay_full.json

# ---- live runs (spend money). Official scoring needs OPENAI_API_KEY (user simulator + judges). ----
bench:   ## official text-v1 subset for one domain: make bench DOMAIN=retail TRIALS=4 GATE=enforce
	GOVAGENT_RUN_NAME=$(RUN) GOVAGENT_GATE_MODE=$(GATE) GOVAGENT_EFFORT=$(EFFORT) \
	$(PY) -m govagent.bench run --benchmark text --language en --domain $(DOMAIN) \
	  --agent governed_react --agent-llm $(MODEL) --user-llm $(USER_MODEL) \
	  --num-trials $(TRIALS) --max-concurrency 4 --save-to $(RUN)

bench-claude-only:   ## no OpenAI key: Claude plays the customer, substring scoring. NOT leaderboard-comparable.
	GOVAGENT_RUN_NAME=$(RUN)-claudeuser GOVAGENT_GATE_MODE=$(GATE) GOVAGENT_EFFORT=$(EFFORT) \
	$(PY) -m govagent.bench run --domain $(DOMAIN) --task-set-name $(DOMAIN) \
	  --agent governed_react --agent-llm $(MODEL) --user-llm anthropic/claude-sonnet-5-5 \
	  --communicate-scorer substring --num-trials $(TRIALS) --max-concurrency 4 --save-to $(RUN)-claudeuser

ablation:    ## same model, gate on vs off
	$(MAKE) bench GATE=enforce
	$(MAKE) bench GATE=off

analyze:     ## make analyze FILES="<tau2 results json> <another>"
	$(PY) -m evals.analyze $(FILES) --audit traces/audit.jsonl

chat:        ## you are the customer AND the supervisor who signs off on high-risk writes
	$(PY) -m govagent.runtime.chat --domain $(DOMAIN) --approver human_on_risk

trace:       ## render one task's trajectory: make trace RUN=airline-enforce-medium TASK=19
	$(PY) -m govagent.tracing.view traces/$(RUN).spans.jsonl --task $(TASK) --html results/trace_$(TASK).html

.PHONY: setup test demo gate-eval bench bench-claude-only ablation analyze chat trace
