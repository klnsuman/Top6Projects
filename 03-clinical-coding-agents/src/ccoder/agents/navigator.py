"""Hierarchy Navigator: one instance per finding, run in parallel.

Instead of asking a model to *recall* a code (where small models hallucinate), it walks the official
ICD-10-CM tree the way a coder uses the book:

  1. entry points: BM25 over the Alphabetic Index + tabular descriptions (deterministic, top 12)
  2. the LLM picks the best entry point for this finding, or says none fits
  3. while the node has children: the LLM picks one child (by number) using the note around the evidence
  4. if a 7th character is required, the LLM picks it from that category's own 7th-character list

The model only ever chooses from real options, so every output is a code that exists; billability is then
guaranteed by construction. The path walked is kept for the audit trail.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from ..icd import ICD10CM
from ..schema import Candidate, Finding, Note

SYSTEM = """You are a certified ICD-10-CM coder choosing codes from the official code list.
Pick only from the numbered options. Choose the most specific option that the documentation supports.
If the documentation does not state a detail (side, stage, type, acuity, organism), choose the option
labelled unspecified rather than guessing."""

NONE = "NONE"


def context(note: Note, f: Finding, width: int = 350) -> str:
    a, b = max(0, f.start - width), min(len(note.text), f.start + len(f.quote) + width)
    return note.text[a:b].replace("\n", " ")


class HierarchyNavigator:
    def __init__(self, icd: ICD10CM, llm, entry_k: int = 12, max_depth: int = 6, workers: int = 4):
        self.icd, self.llm, self.k, self.max_depth, self.workers = icd, llm, entry_k, max_depth, workers

    def run_all(self, note: Note, findings: List[Finding], hints: dict = None) -> List[Candidate]:
        hints = hints or {}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results = list(pool.map(lambda f: self.navigate(note, f, hints.get(f.fid, "")), findings))
        return [c for c in results if c is not None]

    def _ask(self, note: Note, f: Finding, question: str, options: List[tuple], hint: str,
             allow_none: bool = False, steps: Optional[list] = None) -> Optional[int]:
        """options: (key, label). The model answers with a key, constrained by a JSON-schema enum, so it can
        only name a real option. Answering with the code itself worked better than option numbers on qwen3:4b."""
        keys = [k for k, _ in options] + ([NONE] if allow_none else [])
        listing = "\n".join(f"{k}: {label}" for k, label in options)
        user = (f"Finding: {f.query}\nEvidence: \"{f.quote}\"\nNote excerpt: ...{context(note, f, 250)}...\n"
                + (f"Reviewer feedback from the previous attempt: {hint}\n" if hint else "")
                + f"\n{question}\nOptions:\n{listing}\n"
                + (f"Answer with one option code, or {NONE} if no option is about this condition." if allow_none
                   else "Answer with one option code."))
        schema = {"type": "object", "required": ["code"], "properties": {"code": {"type": "string", "enum": keys}}}
        out = self.llm.json("navigator", SYSTEM, user, schema)
        k = (out or {}).get("code")
        if steps is not None:   # model confidence for this choice, if the backend gave token probabilities
            steps.append((out or {}).get("_conf", {}).get("code") or {"choice": k, "p": None})
        if k not in keys or k == NONE:
            return len(options) if k == NONE else None
        return keys.index(k)

    def navigate(self, note: Note, f: Finding, hint: str = "") -> Optional[Candidate]:
        hits = self.icd.search(f.query, k=self.k)
        entries = [c for c, _, _ in hits if self.icd.get(self.icd._base(c))]
        if not entries:
            return Candidate("", f.fid, [], status="review", reasons=["no index entry found for this finding"])
        opts = [(c, self.icd.desc(c)) for c in entries]
        steps: List[dict] = []
        i = self._ask(note, f, "Which code best matches the finding?", opts, hint, allow_none=True, steps=steps)
        path: List[str] = []
        if i is None or i == len(entries):
            return Candidate("", f.fid, [], status="review",
                             reasons=["navigator found no fitting entry point" if i is not None else "navigator gave no valid answer"])
        code = entries[i]
        node = self.icd.get(self.icd._base(code))
        path.append(node.code)
        for _ in range(self.max_depth):
            if not node.children:
                break
            kids = node.children
            j = self._ask(note, f, f"{node.code} {node.desc} is not specific enough to report. Which subcode fits?",
                          [(k, self.icd.desc(k)) for k in kids], hint, steps=steps)
            if j is None:   # fall back to the 'unspecified' child, and say so
                k = self.icd.unspecified_child(node.code)
                if not k:
                    return Candidate(node.code, f.fid, path, status="review", reasons=["navigator stopped at a non-billable level"])
                node = self.icd.get(k)
                path.append(node.code + " (fallback: unspecified)")
                continue
            node = self.icd.get(kids[j])
            path.append(node.code)
        code = node.code
        seven = self.icd.seven_chr_def(code)
        if seven:
            chars = sorted(seven)
            j = self._ask(note, f, f"{code} needs a 7th character (encounter type / episode):",
                          [(ch, seven[ch]) for ch in chars], hint, steps=steps)
            ch = chars[j] if j is not None else ("A" if "A" in seven else chars[0])
            code = (code.replace(".", "").ljust(6, "X") + ch)
            code = f"{code[:3]}.{code[3:]}"
            path.append(code)
        ps = [st["p"] for st in steps if st.get("p") is not None]
        conf = None
        if ps and len(ps) == len(steps):            # every choice scored: path probability = product
            conf = 1.0
            for q in ps:
                conf *= q
        return Candidate(code, f.fid, path, "navigator", reasons=[f"navigated: {' > '.join(path)}"],
                         llm_conf=None if conf is None else round(conf, 4), llm_steps=steps)
