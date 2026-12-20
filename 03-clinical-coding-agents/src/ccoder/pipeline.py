"""The whole chart flow, one note in, one coded chart out:

  Extractor + Prior -> Supervisor (policy, cascade gate, fan-out) -> Navigator x N (parallel)
  -> [ Guideline Engine -> Critic (unsettled only) -> Arbiter ] x up to 3 rounds, with typed repair:
         navigator  re-navigate the finding with the critic's feedback
         extractor  re-read the evidence for that quote (assertion / wording problems)
         companion  find a required companion code (e.g. CKD stage for E11.22)
  -> Coverage check -> Guideline Engine on the final set -> Finalize (sequence, route)

Output: result dict (every code with evidence, path, rules, confidence, status) + audit events.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from . import arbiter
from .agents.critic import EvidenceCritic
from .agents.extractor import EvidenceExtractor
from .agents.navigator import HierarchyNavigator
from .agents.supervisor import Supervisor, apply_policy, grounding_overlap
from .icd import ICD10CM
from .rules import GuidelineEngine
from .schema import Candidate, Finding, Note


class Audit:
    def __init__(self, note_id: str):
        self.note_id, self.events = note_id, []

    def log(self, agent: str, event: str, **data):
        self.events.append({"ts": round(time.time(), 3), "note_id": self.note_id, "agent": agent, "event": event, **data})

    def write(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            for e in self.events:
                f.write(json.dumps(e, default=str) + "\n")


class CodingPipeline:
    def __init__(self, llm, prior=None, icd: Optional[ICD10CM] = None, cascade_threshold: float = 0.9,
                 coverage_threshold: float = 0.95, workers: int = None):
        workers = workers or int(os.getenv("CCODER_WORKERS", "1"))   # 1 on a 16 GB laptop; raise with a GPU server
        self.icd = icd or ICD10CM.load()
        self.llm = llm
        self.prior = prior
        self.extractor = EvidenceExtractor(llm)
        self.supervisor = Supervisor(self.icd, cascade_threshold)
        self.navigator = HierarchyNavigator(self.icd, llm, workers=workers)
        self.engine = GuidelineEngine(self.icd)
        self.critic = EvidenceCritic(self.icd, llm)
        self.coverage_tau = coverage_threshold

    # --------------------------------------------------------------------------------------------- run
    def run(self, note: Note) -> dict:
        t0 = time.perf_counter()
        audit = Audit(note.note_id)
        findings, dropped = self.extractor.run(note)
        audit.log("extractor", "findings", findings=[asdict(f) for f in findings], dropped=dropped)
        prior = self.prior.predict(note.text) if self.prior else []
        audit.log("prior", "top_k", model=getattr(self.prior, "name", None), codes=[asdict(p) for p in prior])

        cascade, to_nav, dismissed = self.supervisor.route(note, findings, prior)
        fmap: Dict[str, Finding] = {f.fid: f for f in findings}
        audit.log("supervisor", "routed", cascade=[c.code for c in cascade], navigate=[f.fid for f in to_nav],
                  dismissed=[{"fid": f.fid, "reason": f.reason} for f in dismissed])
        cands = cascade + self.navigator.run_all(note, to_nav)
        audit.log("navigator", "codes", codes=[{"fid": c.fid, "code": c.code, "path": c.path} for c in cands])

        repairs_tried = 0
        for rnd in range(arbiter.MAX_ROUNDS + 1):
            cands = self.engine.run(note, cands, fmap)
            audit.log("guideline_engine", "checked", round=rnd,
                      codes=[{"code": c.code, "settled": c.settled, "flags": c.flags, "rules": c.rules} for c in cands])
            self.critic.review(note, cands, fmap)
            arbiter.decide_all(cands, fmap, rnd)
            audit.log("arbiter", "decided", round=rnd,
                      codes=[{"code": c.code, "status": c.status, "target": c.repair_target, "conf": c.confidence,
                              "critic": c.critic} for c in cands])
            todo = [c for c in cands if c.status == "repair"]
            if not todo:
                break
            repairs_tried += len(todo)
            cands = self._repair(note, cands, todo, fmap, prior, audit)

        live = [c for c in cands if c.status in ("accept", "review") and c.code]
        gaps = self._coverage(note, findings, live, cands, prior)
        audit.log("coverage", "checked", gaps=gaps)
        before = {id(c): c.status for c in live}
        live = self.engine.run(note, live, fmap)       # final set, after rejections (combos may change)
        for c in live:   # demote only for problems the critic has not already cleared for this exact code
            cleared = (c.critic or {}).get("code") == c.code and (c.critic or {}).get("verdict") == "supported"
            soft = {"specificity", "weak_grounding", "symptom_with_dx", "verify"}
            open_flags = [x for x in c.flags if not (cleared and x in soft)]
            if c.settled == "unsettled" and before.get(id(c)) == "accept" and open_flags:
                c.status = "review"
                c.reasons.append(f"final guideline pass: {', '.join(open_flags)}")
        ordered = self._sequence(note, live, fmap)
        rejected = [c for c in cands if c.status == "reject"]
        needs_review = [c for c in ordered if c.status == "review"]
        route = "auto_finalize" if ordered and not needs_review and not gaps else "human_review"
        audit.log("finalize", "routed", route=route, codes=[c.code for c in ordered])
        result = {
            "note_id": note.note_id, "setting": note.setting, "route": route,
            "codes": [self._export(c, fmap) for c in ordered],
            "rejected": [self._export(c, fmap) for c in rejected],
            "dismissed_findings": [{"quote": f.quote, "assertion": f.assertion, "reason": f.reason} for f in dismissed],
            "coverage_gaps": gaps, "repairs": repairs_tried,
            "latency_s": round(time.perf_counter() - t0, 2),
        }
        return {"result": result, "audit": audit}

    # --------------------------------------------------------------------------------------- repairs
    def _repair(self, note, cands, todo, fmap, prior, audit) -> List[Candidate]:
        keep = [c for c in cands if c.status != "repair"]
        for c in todo:
            f = fmap.get(c.fid)
            if c.repair_target == "companion" and f is not None:
                for flag in [x for x in c.flags if x.startswith("missing_companion")]:
                    parts = flag.split(":", 2)
                    pref = parts[1]
                    what = parts[2] if len(parts) > 2 else \
                        {"N18": "chronic kidney disease stage", "I50": "heart failure type"}.get(pref, pref)
                    comp = Finding(f"{f.fid}-{pref}", f.quote, f.start, f"{what} ({f.condition})", "present", query=what)
                    fmap[comp.fid] = comp
                    new = self.navigator.navigate(note, comp, hint=f"find the {what} documented in the note")
                    if new and new.code.replace(".", "").startswith(pref.replace(".", "")):
                        new.source = "navigator"
                        keep.append(new)
                        audit.log("repair", "companion", owner=c.code, added=new.code)
                c.status = "pending"
                keep.append(c)
            elif c.repair_target == "extractor" and f is not None:
                found, _ = self.extractor.run(Note(note.note_id, note.text, note.setting), focus=f.quote)
                near = [g for g in found if abs(g.start - f.start) < 200] or found[:1]
                if near:
                    g = near[0]
                    g.fid = f.fid
                    apply_policy(g, note.setting)
                    fmap[f.fid] = g
                    audit.log("repair", "re-extracted", fid=f.fid, before=f.condition, after=g.condition,
                              assertion=g.assertion, action=g.action)
                    if g.action == "code":
                        new = self.navigator.navigate(note, g)
                        if new:
                            keep.append(new)
                    else:
                        c.status = "reject"
                        c.reasons.append(f"re-extraction: {g.reason}")
                        keep.append(c)
            elif f is not None:
                hint = (c.critic or {}).get("detail_found") or (c.critic or {}).get("rationale") or "; ".join(c.rules[-2:])
                new = self.navigator.navigate(note, f, hint=f"previous code {c.code} was not accepted: {hint}")
                audit.log("repair", "re-navigated", fid=c.fid, before=c.code, after=new.code if new else None)
                if new:
                    keep.append(new)
        return keep

    # -------------------------------------------------------------------------------------- coverage
    def _coverage(self, note, findings, live, all_cands, prior) -> List[dict]:
        gaps = []
        covered = {c.fid for c in all_cands if c.code and c.status in ("accept", "review", "reject")}
        for f in findings:
            if f.action == "code" and f.fid not in covered:
                gaps.append({"type": "finding_not_coded", "fid": f.fid, "quote": f.quote})
        codes = {c.code for c in live}
        cats = {c.code[:3] for c in live}
        has_dx = any(c[:1] not in "RZ" for c in codes)
        for p in prior:   # a confident prior code no finding talks about = something the extractor may have missed
            if p.prob < self.coverage_tau or p.code in codes or p.code[:3] in cats:
                continue
            if p.code.startswith("R") and has_dx:      # symptoms are usually integral to a coded diagnosis (I.B.5)
                continue
            if any(grounding_overlap(self.icd, p.code, f.condition) >= 0.5 for f in findings):
                continue
            gaps.append({"type": "prior_not_explained", "code": p.code, "prob": p.prob, "desc": self.icd.desc(p.code)})
        if note.setting == "outpatient" and any(f.assertion == "uncertain" for f in findings) and not live:
            gaps.append({"type": "symptoms_not_coded", "rule": "IV.H: code the symptoms when the diagnosis is uncertain"})
        return gaps

    # ------------------------------------------------------------------------------------- finalize
    def _sequence(self, note, live, fmap) -> List[Candidate]:
        """Heuristic order: discharge-diagnosis section first, then by position; manifestations after etiology;
        Z codes last. Principal-diagnosis selection (Section II) needs the full record - review if unsure."""
        low = note.text.lower()
        dx_at = max(low.find("discharge diagnos"), low.find("final diagnos"))

        def key(c: Candidate):
            f = fmap.get(c.fid)
            pos = f.start if f else 10 ** 9
            in_dx = dx_at >= 0 and pos >= dx_at
            manif = "in diseases classified elsewhere" in self.icd.desc(c.code).lower()
            return (c.code.startswith("Z"), manif, not in_dx, pos)
        return sorted(live, key=key)

    def _export(self, c: Candidate, fmap) -> dict:
        f = fmap.get(c.fid)
        return {"code": c.code, "desc": self.icd.desc(c.code), "status": c.status, "confidence": c.confidence,
                "model_p": arbiter.model_confidence(c), "nav_p": c.llm_conf, "nav_steps": c.llm_steps,
                "source": c.source, "evidence": f.quote if f else None, "assertion": f.assertion if f else None,
                "path": c.path, "rules": c.rules, "critic": c.critic, "reasons": c.reasons}
