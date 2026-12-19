"""Evidence Extractor: finds coded-worthy conditions as grounded spans with an assertion status.

The LLM proposes findings; code keeps only those whose quote is actually in the note (grounding), and a
deterministic cue scan (NegEx-style) overrides the LLM's assertion when the text around the quote clearly
says "no", "possible", "history of" or "mother had". A 4B local model gets assertions wrong often enough
that this check is worth its few lines; every override is recorded on the finding.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from ..schema import ASSERTIONS, Finding, Note

SYSTEM = """You are a clinical documentation specialist preparing a chart for ICD-10-CM coding.
List the diagnoses a coder would report: diseases, injuries, complications, and statuses that affect care
(long-term drug use, dependence, dialysis, implants, BMI, tobacco use, personal or family history).
Rules:
- Prefer the wording of the Discharge Diagnoses / Assessment section when it exists.
- Do NOT list signs or symptoms that are explained by a listed diagnosis (fever and cough with pneumonia):
  ICD-10-CM guideline I.B.5. List a symptom only when no diagnosis explains it.
- Do NOT list lab values, medications, procedures or test results on their own.
- List each condition once.
For each one give:
- quote: the exact words from the note (3 to 12 words)
- condition: the condition in plain medical words, as specific as the note allows (type, stage, acuity, site, organism)
- assertion: present, negated (ruled out / denied / absent), uncertain (possible, probable, suspected, likely, rule out),
  history (past, resolved), or family (a relative's condition)
Do not invent anything that is not written in the note."""

SCHEMA = {"type": "object", "required": ["findings"], "properties": {"findings": {"type": "array", "items": {
    "type": "object", "required": ["quote", "condition", "assertion"],
    "properties": {"quote": {"type": "string"}, "condition": {"type": "string"},
                   "assertion": {"type": "string", "enum": list(ASSERTIONS)}}}}}}

# Checked in order; the first cue found in the window before the quote (same sentence) wins.
CUES: List[Tuple[str, re.Pattern]] = [
    ("negated", re.compile(r"\b(no|denies|denied|negative for|without|ruled out|free of|not)\b", re.I)),
    ("family", re.compile(r"\b(mother|father|sister|brother|sibling|grand(mother|father)|family history|fhx|maternal|paternal)\b", re.I)),
    ("history", re.compile(r"\b(history of(?! present illness)|h/o|hx of|status post|s/p|remote|resolved|in remission)\b", re.I)),
    ("uncertain", re.compile(r"\b(possible|possibly|probable|probably|suspected|suspect|likely|rule out|r/o|concern for|"
                             r"questionable|cannot exclude|consistent with|compatible with|presumed|working diagnosis)\b", re.I)),
]
PMH_HEADER = re.compile(r"(past medical history|pmh|past history)\s*:", re.I)


def tokens_lc(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def _norm_ws(s: str) -> str:
    return " ".join(s.split()).lower()


def locate(note: str, quote: str) -> Optional[int]:
    """Exact (whitespace/case-insensitive) match of the quote in the note; returns the start offset."""
    q = _norm_ws(quote).strip(" .,;:")
    if len(q) < 3:
        return None
    flat, offsets = [], []
    prev_space = False
    for i, ch in enumerate(note):
        if ch.isspace():
            if prev_space:
                continue
            flat.append(" ")
            prev_space = True
        else:
            flat.append(ch.lower())
            prev_space = False
        offsets.append(i)
    pos = "".join(flat).find(q)
    return offsets[pos] if pos >= 0 else None


def cue_assertion(note: str, start: int, quote: str) -> Tuple[Optional[str], str]:
    """Look back to the start of the sentence (max 80 chars) and inside the quote for assertion cues."""
    left = note[max(0, start - 80):start]
    cut = max(left.rfind("."), left.rfind("\n"), left.rfind(";"))
    window = (left[cut + 1:] if cut >= 0 else left) + " " + quote
    for label, rx in CUES:
        m = rx.search(window)
        if m:
            if label == "negated" and m.group(1).lower() == "not" and "not ruled out" in window.lower():
                continue
            return label, m.group(0)
    return None, ""


def in_pmh_section(note: str, start: int) -> bool:
    """Conditions listed under Past Medical History are chronic/ongoing unless stated as resolved."""
    head = note[:start]
    last_header = max((m.start() for m in re.finditer(r"\n\s*[A-Z][A-Za-z /]+:", head)), default=-1)
    pmh = max((m.start() for m in PMH_HEADER.finditer(head)), default=-2)
    return pmh >= 0 and pmh >= last_header - 1


def chunks(text: str, size: int = 9000, overlap: int = 600) -> List[Tuple[int, str]]:
    if len(text) <= size:
        return [(0, text)]
    out, i = [], 0
    while i < len(text):
        out.append((i, text[i:i + size]))
        i += size - overlap
    return out


class EvidenceExtractor:
    def __init__(self, llm):
        self.llm = llm

    def run(self, note: Note, focus: str = "") -> Tuple[List[Finding], List[dict]]:
        findings: List[Finding] = []
        dropped: List[dict] = []
        seen = set()
        parts = chunks(note.text)
        if focus:   # repair: re-read only the passage around the contested quote
            at = locate(note.text, focus) or 0
            parts = [(0, note.text[max(0, at - 400): at + len(focus) + 400])]
        for _, chunk in parts:
            user = f"Setting: {note.setting}\n" + (f"Re-check this specifically: {focus}\n" if focus else "") + \
                   f"NOTE:\n{chunk}"
            out = self.llm.json("extractor", SYSTEM, user, SCHEMA) or {"findings": []}
            for f in out.get("findings", []):
                quote, cond = (f.get("quote") or "").strip(), (f.get("condition") or "").strip()
                start = locate(note.text, quote)
                if start is None or not cond:
                    dropped.append({"quote": quote, "condition": cond, "reason": "ungrounded: quote not found in note"})
                    continue
                key = " ".join(tokens_lc(cond))
                if key in seen:
                    continue
                seen.add(key)
                llm_a = f.get("assertion") if f.get("assertion") in ASSERTIONS else "present"
                cue, cue_text = cue_assertion(note.text, start, quote)
                # a non-'present' label needs words in the text that say so; otherwise keep it present and
                # record the disagreement (llm_assertion != assertion) so the Arbiter treats it as contested
                final = cue or "present"
                if final == "present" and llm_a == "present" and in_pmh_section(note.text, start):
                    cue_text = "listed under past medical history (treated as chronic, present)"
                findings.append(Finding(fid=f"f{len(findings) + 1}", quote=note.text[start:start + len(quote)],
                                        start=start, condition=cond, assertion=final, llm_assertion=llm_a,
                                        cue=cue_text))
        return findings, dropped
