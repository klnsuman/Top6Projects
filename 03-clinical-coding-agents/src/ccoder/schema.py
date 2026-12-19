"""Shared records passed between agents. Everything is a plain dataclass so it serializes into the audit log."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

ASSERTIONS = ("present", "negated", "uncertain", "history", "family")


@dataclass
class Note:
    note_id: str
    text: str
    setting: str = "inpatient"          # inpatient | outpatient  (changes the uncertain-diagnosis rule)


@dataclass
class Finding:
    fid: str
    quote: str                          # exact text from the note
    start: int                          # character offset of the quote in the note
    condition: str                      # normalized condition name, e.g. "type 2 diabetes mellitus"
    assertion: str                      # one of ASSERTIONS (after the deterministic cue check)
    llm_assertion: str = ""
    cue: str = ""                       # the cue phrase that decided/overrode the assertion, if any
    action: str = "code"                # code | dismiss
    query: str = ""                     # what the Navigator searches for (may differ: "personal history of X")
    reason: str = ""                    # why dismissed / how the policy treated it


@dataclass
class PriorCode:
    code: str
    prob: float
    matched: str = ""


@dataclass
class Candidate:
    code: str
    fid: str                            # finding it came from ("" for codes added by a rule)
    path: List[str] = field(default_factory=list)   # hierarchy path the Navigator walked, or ["cascade"]
    source: str = "navigator"           # navigator | cascade | rule
    status: str = "pending"             # accept | review | reject | repair
    reasons: List[str] = field(default_factory=list)
    rules: List[str] = field(default_factory=list)  # rule ids + guideline citations
    critic: Optional[dict] = None
    confidence: float = 0.0
    repair_target: str = ""             # navigator | extractor
    settled: str = ""                   # set by the Guideline Engine: accept | reject | unsettled
    flags: List[str] = field(default_factory=list)  # why unsettled: specificity, excludes1:<code>, ...

    def to_dict(self):
        return asdict(self)
