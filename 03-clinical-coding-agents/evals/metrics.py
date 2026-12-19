"""Set-based coding metrics (the MIMIC coding literature reports micro/macro F1 over admission code sets)."""
from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score(pairs: Iterable[Tuple[Set[str], Set[str]]]) -> dict:
    """pairs: (predicted codes, gold codes) per chart."""
    tp = fp = fn = 0
    per = defaultdict(lambda: [0, 0, 0])
    n = 0
    for pred, gold in pairs:
        n += 1
        for c in pred | gold:
            hit = (c in pred, c in gold)
            if hit == (True, True):
                tp += 1; per[c][0] += 1
            elif hit[0]:
                fp += 1; per[c][1] += 1
            else:
                fn += 1; per[c][2] += 1
    mp, mr, mf = prf(tp, fp, fn)
    macro = [prf(*v) for c, v in per.items() if v[0] + v[2] > 0]   # codes present in gold
    return {"charts": n, "tp": tp, "fp": fp, "fn": fn,
            "micro_p": round(mp, 3), "micro_r": round(mr, 3), "micro_f1": round(mf, 3),
            "macro_f1": round(sum(x[2] for x in macro) / len(macro), 3) if macro else 0.0}


def category(codes: Set[str]) -> Set[str]:
    return {c.replace(".", "")[:3] for c in codes}
