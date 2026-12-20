"""Is the model's confidence trustworthy? Reliability table + ECE over every coded output that has a model
probability, and what an auto-accept floor would do at different thresholds.

  python -m evals.calibration results/synthetic_qwen3-4b/predictions.jsonl

A code counts as correct if it is in the chart's gold set. Calibrated means: of the codes the model gave ~0.9,
~90% are right. ECE (expected calibration error) is the average gap, weighted by how many codes fall in each bin.
"""
import json
import sys
from pathlib import Path

BINS = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.0001)]


def load(path):
    out = []
    for line in open(path):
        r = json.loads(line)
        gold = set(r["gold"])
        for c in r["result"]["codes"] + r["result"].get("rejected", []):
            if c.get("model_p") is not None:
                out.append((c["model_p"], c["code"] in gold, c["status"], c["source"]))
    return out


def report(rows):
    table, ece, n = [], 0.0, len(rows)
    for lo, hi in BINS:
        b = [r for r in rows if lo <= r[0] < hi]
        if not b:
            continue
        conf = sum(r[0] for r in b) / len(b)
        acc = sum(r[1] for r in b) / len(b)
        ece += len(b) / n * abs(conf - acc)
        table.append({"bin": f"{lo:.2f}-{min(hi, 1):.2f}", "codes": len(b), "mean_conf": round(conf, 3), "accuracy": round(acc, 3)})
    curve = []
    for t in (0.0, 0.5, 0.8, 0.9, 0.95, 0.99):
        kept = [r for r in rows if r[0] >= t]
        curve.append({"floor": t, "codes_above": len(kept), "share": round(len(kept) / n, 3) if n else 0,
                      "precision_above": round(sum(r[1] for r in kept) / len(kept), 3) if kept else None})
    return {"codes_scored": n, "overall_accuracy": round(sum(r[1] for r in rows) / n, 3) if n else None,
            "ece": round(ece, 3), "reliability": table, "floor_curve": curve}


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/synthetic_qwen3-4b/predictions.jsonl")
    res = report(load(path))
    (path.parent / "calibration.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
