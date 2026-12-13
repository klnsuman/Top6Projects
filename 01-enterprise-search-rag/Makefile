PY ?= python
export PYTHONPATH := src

install:      ; $(PY) -m pip install -r requirements.txt
install-full: ; $(PY) -m pip install -r requirements-full.txt
data:         ; $(PY) data/generate_sample.py
test:         ; $(PY) -m pytest -q tests
eval:         ; $(PY) evals/run_eval.py --top-k 3 --repeat 3
eval-full:    ; $(PY) evals/run_eval.py --top-k 3 --embedders hashing bge-small --rerankers none lexical cross-encoder
bench:        ; $(PY) evals/latency_bench.py --requests 500 --concurrency 8
serve:        ; uvicorn esearch.api:app --port 8000
ask:          ; $(PY) -m esearch.cli "$(Q)"
docker:       ; docker build -t enterprise-search . && docker run -p 8000:8000 enterprise-search

.PHONY: install install-full data test eval eval-full bench serve ask docker
