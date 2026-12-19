"""ICD-10-CM FY2027, parsed from the official CDC/NCHS XML (tabular list + alphabetic index).

Everything deterministic about codes lives here: the hierarchy the Navigator walks, whether a code is
billable (a leaf, with a valid 7th character where one is required), the instructional notes the Guideline
Engine enforces (Excludes1/2, Code first, Use additional code, Code also, inherited from ancestors), and a
BM25 search over index terms + tabular descriptions that gives the Navigator its entry points.
"""
from __future__ import annotations

import math
import pickle
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/icd10cm/icd10cm-table-and-index-2027"
CACHE = ROOT / "data/processed/icd10cm_2027.pkl"
NOTE_KINDS = ("includes", "inclusionTerm", "excludes1", "excludes2", "codeFirst", "useAdditionalCode", "codeAlso")
CODE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)(-?)")
RANGE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)-?\s*-\s*([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)")
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = {"of", "the", "and", "or", "with", "without", "in", "to", "due", "a", "an", "by", "for", "on", "other",
        "nos", "not", "elsewhere", "classified", "specified", "type", "unspecified", "as", "at", "from"}


def norm(code: str) -> str:
    """'E1122' / 'e11.22' -> 'E11.22' (MIMIC stores codes without the dot)."""
    c = code.strip().upper().replace(".", "")
    return c if len(c) <= 3 else f"{c[:3]}.{c[3:]}"


def stem(t: str) -> str:
    """Tiny plural folding so 'anticoagulant' matches 'anticoagulants'."""
    return t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t


def tokens(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


@dataclass
class Node:
    code: str
    desc: str
    parent: Optional[str]
    children: List[str] = field(default_factory=list)
    notes: Dict[str, List[str]] = field(default_factory=dict)
    seven_chr: Dict[str, str] = field(default_factory=dict)   # 7th character -> meaning, if defined here


@dataclass(frozen=True)
class Ref:
    """A code reference inside an instructional note: 'E08.-', 'Z79.4', 'N18.1-N18.6'."""
    lo: str
    hi: str

    def covers(self, code: str) -> bool:
        c = norm(code).replace(".", "")
        lo, hi = self.lo.replace(".", ""), self.hi.replace(".", "")
        if lo == hi:
            return c.startswith(lo)
        return lo <= c[:len(lo)] and c[:len(hi)] <= hi


def parse_refs(note: str) -> List[Ref]:
    refs, spans = [], []
    for m in RANGE_RE.finditer(note):
        refs.append(Ref(norm(m.group(1)), norm(m.group(2))))
        spans.append(m.span())
    for m in CODE_RE.finditer(note):
        if any(a <= m.start() < b for a, b in spans):
            continue
        refs.append(Ref(norm(m.group(1)), norm(m.group(1))))
    return refs


class ICD10CM:
    def __init__(self, nodes: Dict[str, Node], index: List[Tuple[str, str]]):
        self.nodes = nodes
        self.index = index                       # (term path, code or partial code like 'I13.-')
        self._build_search()

    # ---------------------------------------------------------------- loading
    @classmethod
    @lru_cache(maxsize=1)
    def load(cls) -> "ICD10CM":
        if CACHE.exists():
            with open(CACHE, "rb") as f:
                nodes, index = pickle.load(f)
        else:
            nodes, index = _parse_tabular(RAW / "icd10cm-tabular_-2027.xml"), _parse_index(RAW / "icd10cm-index-2027.xml")
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            with open(CACHE, "wb") as f:
                pickle.dump((nodes, index), f)
        return cls(nodes, index)

    # ---------------------------------------------------------------- structure
    def get(self, code: str) -> Optional[Node]:
        return self.nodes.get(norm(code))

    def ancestors(self, code: str) -> List[Node]:
        out, n = [], self.get(code)
        while n is not None:
            out.append(n)
            n = self.nodes.get(n.parent) if n.parent else None
        return out

    def seven_chr_def(self, code: str) -> Dict[str, str]:
        for a in self.ancestors(self._base(code)):
            if a.seven_chr:
                return a.seven_chr
        return {}

    def _base(self, code: str) -> str:
        """Strip a 7th character (and X placeholders) to find the tabular node: S02.62XA -> S02.62."""
        c = norm(code)
        if c in self.nodes:
            return c
        raw = c.replace(".", "")
        if len(raw) == 7:
            stem = raw[:6].rstrip("X")
            return norm(stem) if norm(stem) in self.nodes else c
        return c

    def is_billable(self, code: str) -> Tuple[bool, str]:
        c = norm(code)
        raw = c.replace(".", "")
        base = self._base(c)
        node = self.nodes.get(base)
        if node is None:
            return False, f"{c} is not in the FY2027 ICD-10-CM tabular list"
        if node.children:
            return False, f"{c} is a category/subcategory; a more specific code is required (I.B.2 level of detail)"
        seven = self.seven_chr_def(base)
        if seven:
            if len(raw) != 7:
                return False, f"{c} requires a 7th character ({'/'.join(sorted(seven))}) (I.A.5)"
            if raw[6] not in seven:
                return False, f"7th character '{raw[6]}' is not valid for {base} (I.A.5)"
            padded = base.replace(".", "").ljust(6, "X")
            if raw[:6] != padded:
                return False, f"{c} needs placeholder X before the 7th character (I.A.4)"
            return True, "billable with 7th character"
        if c != base:
            return False, f"{c} has characters that {base} does not take"
        return True, "billable leaf code"

    def desc(self, code: str) -> str:
        n = self.get(self._base(code))
        if n is None:
            return "?"
        seven = self.seven_chr_def(n.code)
        raw = norm(code).replace(".", "")
        if seven and len(raw) == 7 and raw[6] in seven:
            return f"{n.desc}, {seven[raw[6]]}"
        return n.desc

    def notes(self, code: str, kind: str, inherited: bool = True) -> List[str]:
        nodes = self.ancestors(self._base(code)) if inherited else [self.get(self._base(code))]
        return [t for n in nodes if n for t in n.notes.get(kind, [])]

    def excludes1_conflict(self, a: str, b: str) -> Optional[str]:
        """Return the Excludes1 note text if code a's (inherited) Excludes1 notes cover code b."""
        for note in self.notes(a, "excludes1"):
            if any(r.covers(b) for r in parse_refs(note)):
                return note
        return None

    # ---------------------------------------------------------------- search
    def _build_search(self):
        docs: List[Tuple[str, str]] = [(p, c) for p, c in self.index]
        main: List[str] = [(tokens(p) or [""])[0] for p, _ in self.index]
        for n in self.nodes.values():
            docs.append((n.desc, n.code))
            main.append("")
            for t in n.notes.get("inclusionTerm", []):
                docs.append((f"{t} {n.desc}", n.code))
                main.append("")
        self._docs = docs
        self._main = main      # index main term: coders start from it, so a query containing it is a strong signal
        self._toks = [Counter(tokens(t)) for t, _ in docs]
        df = Counter(t for tc in self._toks for t in tc)
        N = len(docs)
        self._idf = {t: math.log(1 + (N - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self._avg = sum(sum(tc.values()) for tc in self._toks) / N
        self._post = defaultdict(list)
        for i, tc in enumerate(self._toks):
            for t in tc:
                self._post[t].append(i)

    def search(self, text: str, k: int = 10) -> List[Tuple[str, float, str]]:
        """BM25 over index term paths + descriptions. Returns (code, score, matched text), best per code."""
        q = set(tokens(text))
        scores: Dict[int, float] = defaultdict(float)
        for t in q:
            idf = self._idf.get(t)
            if idf is None:
                continue
            for i in self._post[t]:
                tc = self._toks[i]
                L = sum(tc.values())
                f = tc[t]
                scores[i] += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * L / self._avg))
        for i in scores:
            if self._main[i] and self._main[i] in q:
                scores[i] *= 1.6
        best: Dict[str, Tuple[float, str]] = {}
        for i, s in sorted(scores.items(), key=lambda x: -x[1]):
            text_i, code = self._docs[i]
            code = norm(code.rstrip("-").rstrip("."))
            if code not in best:
                best[code] = (s, text_i)
            if len(best) >= k:
                break
        return [(c, round(s, 3), t) for c, (s, t) in best.items()]

    def terms(self, code: str) -> set:
        """Words a coder could use for this code: its description, inclusion terms, Alphabetic Index entries
        pointing at it, and the same for its ancestors up to the category."""
        if not hasattr(self, "_terms"):
            by = defaultdict(set)
            for path, c in self.index:
                by[norm(c).rstrip("-").rstrip(".")].update(tokens(path))
            self._terms = by
        node = self.get(self._base(code))
        if node is None:
            return set()
        out = set(tokens(node.desc)) | set(self._terms.get(node.code, ()))
        for t in node.notes.get("inclusionTerm", []):
            out.update(tokens(t))
        for n in self.ancestors(code):     # ancestors add their description only: their index terms belong to siblings too
            if len(n.code) >= 3 and "-" not in n.code:
                out.update(tokens(n.desc))
        return {stem(t) for t in out}

    def unspecified_child(self, code: str) -> Optional[str]:
        n = self.get(code)
        if not n:
            return None
        for c in n.children:
            if "unspecified" in self.nodes[c].desc.lower():
                return c
        return None


# ------------------------------------------------------------------------------------------- parsing
def _text(el) -> str:
    return " ".join("".join(el.itertext()).split())


def _parse_tabular(path: Path) -> Dict[str, Node]:
    nodes: Dict[str, Node] = {}

    def visit(el, parent: Optional[str]):
        code = norm(el.findtext("name"))
        node = Node(code, (el.findtext("desc") or "").strip(), parent)
        for kind in NOTE_KINDS:
            for block in el.findall(kind):
                node.notes.setdefault(kind, []).extend(_text(n) for n in block.findall("note"))
        sd = el.find("sevenChrDef")
        if sd is not None:
            node.seven_chr = {e.get("char"): _text(e) for e in sd.findall("extension")}
        nodes[code] = node
        for child in el.findall("diag"):
            node.children.append(norm(child.findtext("name")))
            visit(child, code)

    root = ET.parse(path).getroot()
    for chapter in root.findall("chapter"):
        for section in chapter.findall("section"):
            for diag in section.findall("diag"):
                visit(diag, None)
    return nodes


def _parse_index(path: Path) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []

    def title(el) -> str:
        t = el.find("title")
        return _text(t) if t is not None else ""

    def visit(el, path_titles: List[str]):
        here = path_titles + [title(el)]
        code = el.findtext("code")
        if code:
            out.append((" ".join(x for x in here if x), code.strip()))
        for t in el.findall("term"):
            visit(t, here)

    root = ET.parse(path).getroot()
    for mt in root.iter("mainTerm"):
        visit(mt, [])
    return out
