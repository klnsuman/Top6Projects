"""A scripted 'model' that plays each agent, so pipeline tests run offline against the real ICD-10-CM data.

- extractor: returns the findings you script for the note (quote / condition / assertion)
- navigator: knows the target code for each finding query and picks the option on the path to it
- critic:    returns the verdict you script per code (default: supported)
"""
import re

from ccoder.llm import FakeLLM

OPT = re.compile(r"^(\S+): ", re.M)


def scripted(findings, targets, critic=None, pair_keep="first"):
    critic = critic or {}

    def handler(agent, user):
        if agent == "extractor":
            focus = re.search(r"Re-check this specifically: (.*)", user)
            if focus:   # repair: return the scripted finding for that quote
                return {"findings": [f for f in findings if f["quote"] in focus.group(1)] or findings[:1]}
            return {"findings": findings}
        if agent == "navigator":
            q = re.search(r"Finding: (.*)", user).group(1).strip()
            hint = re.search(r"Reviewer feedback from the previous attempt: (.*)", user)
            target = targets.get((q, "repair")) if hint and (q, "repair") in targets else targets.get(q)
            keys = OPT.findall(user.split("Options:\n", 1)[1])
            if target is None:
                return {"code": "NONE"}
            if "needs a 7th character" in user:
                return {"code": target.replace(".", "")[-1]}
            t = target.replace(".", "")
            best = max((k for k in keys if t.startswith(k.replace(".", ""))), key=len, default=None)
            return {"code": best or "NONE"}
        if agent == "critic":
            if "Excludes1 conflict" in user:
                return {"keep": pair_keep, "rationale": "scripted"}
            code = re.search(r"Code: (\S+)", user).group(1)
            return critic.get(code, {"verdict": "supported", "rationale": "scripted"})
        return None
    return FakeLLM(handler)
