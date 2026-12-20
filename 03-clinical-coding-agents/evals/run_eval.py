"""Run the pipeline on a dataset and score it.

  python -m evals.run_eval --data synthetic                       # 20 synthetic notes, local qwen3:4b
  python -m evals.run_eval --data mimic --split test --limit 200  # once you have MIMIC-IV-Note access

Writes <out>/predictions.jsonl, <out>/audit.jsonl and <out>/summary.json.
Default out: results/synthetic_<model>/  or  results/mimic_<model>/ (git-ignored: it holds note evidence).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from ccoder.agents.prior import LexicalPrior, TfidfPrior
from ccoder.icd import ICD10CM
from ccoder.llm import OllamaLLM
from ccoder.pipeline import CodingPipeline
from ccoder.schema import Note

from .calibration import load as load_conf, report as conf_report
from .metrics import category, score

ROOT = Path(__file__).resolve().parents[1]


def synthetic(limit=None):
    for i, l in enumerate(open(ROOT / "data/synthetic/notes.jsonl")):
        if limit and i >= limit:
            break
        n = json.loads(l)
        yield {"note": Note(n["note_id"], n["text"], n["setting"]), "gold": n["gold"], "tests": n["tests"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "mimic"], default="synthetic")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default=None)
    ap.add_argument("--prior", choices=["none", "lexical", "tfidf"], default="lexical")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    llm = OllamaLLM(model=a.model)
    icd = ICD10CM.load()
    prior = {"none": None, "lexical": LexicalPrior(icd),
             "tfidf": TfidfPrior(ROOT / "data/processed/tfidf_prior.pkl") if a.prior == "tfidf" else None}[a.prior]
    pipe = CodingPipeline(llm, prior=prior, icd=icd)
    out = a.out or ROOT / "results" / f"{a.data}_{llm.model.replace(':', '-')}"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("predictions.jsonl", "audit.jsonl"):
        (out / f).unlink(missing_ok=True)

    if a.data == "synthetic":
        items = synthetic(a.limit)
    else:
        from ccoder.mimic import iter_discharge
        items = iter_discharge(a.split, limit=a.limit)

    rows, t0 = [], time.time()
    for k, it in enumerate(items, 1):
        res = pipe.run(it["note"])
        r, gold = res["result"], set(it["gold"])
        res["audit"].write(out / "audit.jsonl")
        pred = {c["code"] for c in r["codes"]}
        row = {"note_id": r["note_id"], "gold": sorted(gold), "pred": sorted(pred), "route": r["route"],
               "missed": sorted(gold - pred), "extra": sorted(pred - gold), "result": r}
        rows.append(row)
        with open(out / "predictions.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{k}] {r['note_id']} route={r['route']} tp={len(pred & gold)} fp={len(pred - gold)} "
              f"fn={len(gold - pred)} {r['latency_s']}s  missed={row['missed']} extra={row['extra']}", flush=True)

    auto = [x for x in rows if x["route"] == "auto_finalize"]
    by_source = Counter()
    src_hit = Counter()
    for x in rows:
        for c in x["result"]["codes"]:
            by_source[c["source"]] += 1
            src_hit[c["source"]] += c["code"] in x["gold"]
    summary = {
        "data": a.data, "model": llm.model, "prior": a.prior, "charts": len(rows),
        "full_code": score((set(x["pred"]), set(x["gold"])) for x in rows),
        "category_3char": score((category(set(x["pred"])), category(set(x["gold"]))) for x in rows),
        "auto_finalize_rate": round(len(auto) / len(rows), 3) if rows else 0,
        "auto_finalized_exact_match": sum(set(x["pred"]) == set(x["gold"]) for x in auto),
        "auto_finalized_precision": score((set(x["pred"]), set(x["gold"])) for x in auto)["micro_p"] if auto else None,
        "precision_by_source": {s: round(src_hit[s] / by_source[s], 3) for s in by_source},
        "repairs": sum(x["result"]["repairs"] for x in rows),
        "llm": llm.stats.summary(),
        "wall_s": round(time.time() - t0, 1),
    }
    summary["calibration"] = conf_report(load_conf(out / "predictions.jsonl"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("full_code", "category_3char", "auto_finalize_rate",
                                                  "auto_finalized_precision", "precision_by_source", "calibration")}, indent=2))
    return summary


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
