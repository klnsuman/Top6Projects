PY      := .venv/bin/python
RUN     := PYTHONPATH=src:. $(PY)
CDC     := https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2027
DEMO    := https://physionet.org/static/published-projects/mimic-iv-demo/mimic-iv-clinical-database-demo-2.2.zip

.PHONY: setup data notes test eval eval-mimic rules-demo prior

setup:                      ## venv + deps (uv)
	uv venv --python 3.12 .venv && uv pip install --python $(PY) -e . pytest

data:                       ## public data only: ICD-10-CM FY2027 (CDC) + MIMIC-IV demo (ODbL, no notes)
	mkdir -p data/raw/icd10cm data/raw/mimic_demo
	curl -sSfL -o data/raw/icd10cm-table-and-index-2027.zip $(CDC)/icd10cm-table-and-index-2027.zip
	unzip -oq data/raw/icd10cm-table-and-index-2027.zip -d data/raw/icd10cm/icd10cm-table-and-index-2027
	curl -sSfL -o data/raw/mimic-iv-demo-2.2.zip $(DEMO)
	unzip -oq data/raw/mimic-iv-demo-2.2.zip -d data/raw/mimic_demo
	@echo "Guidelines PDF (for reading, not needed to run): $(CDC)/"

notes:                      ## rebuild the synthetic notes
	$(PY) data/synthetic/build_notes.py

test:                       ## offline: scripted model + real FY2027 code set
	$(PY) -m pytest -q

eval:                       ## 20 synthetic notes on local Ollama (CCODER_MODEL, default qwen3:4b)
	$(RUN) -m evals.run_eval --data synthetic

rules-demo:                 ## Guideline Engine on human-coded MIMIC-IV demo admissions
	$(RUN) -m evals.rules_on_mimic_demo

prior:                      ## after PhysioNet access: TF-IDF prior on the MIMIC-IV train split
	$(RUN) -m evals.train_prior --top 50

eval-mimic:                 ## after PhysioNet access: MIMIC-IV-Note discharge summaries, test split
	$(RUN) -m evals.run_eval --data mimic --split test --limit 200 --prior tfidf
