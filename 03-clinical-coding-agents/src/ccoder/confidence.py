"""Model confidence from token log-probabilities, for answers restricted to a fixed set of options.

Every LLM decision that gates a code is a choice from a JSON-schema enum: the Navigator picks a code, the Critic
picks a verdict. Ollama returns, for each generated token, its log-probability and the top-k alternatives. Two
details matter:

1. Ollama reports the model's distribution *before* the schema mask is applied (at the first position qwen3:4b
   wanted "Okay" with p=0.97, which the schema blocked). So at each position we keep only alternatives that
   continue some allowed option and renormalise over those = the probability under constrained decoding.
2. Options share prefixes (J18.9 / J15.7 / J12.0 share "J1"). We walk the generated value token by token. At each
   step the mass of an alternative token goes to the options that start that way (split evenly, since the model
   never generated past that branch - an approximation). The chosen option gets the product along its own path,
   which is exact.

Result: P(option) for every option, summing to 1. The chosen option's probability is the confidence; the gap to
the runner-up is the margin. These are raw model numbers: calibrate before trusting them (evals/calibration.py).
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional


def option_probs(tokens: List[dict], key: str, options: List[str], top_k_floor: float = 1e-6) -> Optional[Dict[str, float]]:
    """tokens: Ollama `logprobs` list [{token, logprob, top_logprobs: [{token, logprob}]}]. Returns {option: p}."""
    if not tokens or not options:
        return None
    text = "".join(t["token"] for t in tokens)
    m = re.search(r'"%s"\s*:\s*"' % re.escape(key), text)
    if not m:
        return None
    vstart = m.end()
    cands = {o: o + '"' for o in options}
    probs = {o: 0.0 for o in options}
    path_p, pos = 1.0, 0
    for t in tokens:
        tok, end = t["token"], pos + len(t["token"])
        if end <= vstart:
            pos = end
            continue
        pre = text[pos:vstart] if pos < vstart else ""
        s = text[vstart:pos] if pos > vstart else ""
        alive = [o for o, c in cands.items() if c.startswith(s)]
        if len(alive) <= 1 or not tok.startswith(pre):
            break
        alts = {a["token"]: math.exp(a["logprob"]) for a in t.get("top_logprobs", [])}
        alts.setdefault(tok, math.exp(t["logprob"]))
        mass, groups = {}, {}
        for a, p in alts.items():
            if not a.startswith(pre):
                continue
            v = a[len(pre):]
            if not v:
                continue
            g = [o for o in alive if cands[o].startswith(s + v) or (s + v).startswith(cands[o])]
            if g:
                mass[v] = mass.get(v, 0.0) + p
                groups[v] = g
        chosen = tok[len(pre):]
        total = sum(mass.values())
        if chosen not in mass or total <= 0:
            break
        for v, p in mass.items():
            if v != chosen:
                for o in groups[v]:
                    probs[o] += path_p * (p / total) / len(groups[v])
        path_p *= mass[chosen] / total
        pos = end
    text_val = text[vstart:]
    done = [o for o, c in cands.items() if text_val.startswith(c)]
    if done:
        probs[done[0]] += path_p
    else:
        alive = [o for o, c in cands.items() if c.startswith(text_val[: max(0, pos - vstart)])]
        for o in alive:
            probs[o] += path_p / max(1, len(alive))
    z = sum(probs.values())
    if z <= 0:
        return None
    return {o: max(p / z, 0.0) for o, p in probs.items()}


def summarize(probs: Dict[str, float], choice: str) -> dict:
    ranked = sorted(probs.items(), key=lambda x: -x[1])
    p = probs.get(choice, 0.0)
    runner = next((q for o, q in ranked if o != choice), 0.0)
    return {"choice": choice, "p": round(p, 4), "margin": round(p - runner, 4),
            "top": [(o, round(q, 4)) for o, q in ranked[:3]]}
