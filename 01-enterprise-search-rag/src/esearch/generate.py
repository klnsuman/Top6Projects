"""Answer generation.

- ExtractiveGenerator: offline, deterministic. Picks the best-matching sentences from the
  retrieved chunks and cites them. Lets the whole system (and CI) run with no API key.
- ClaudeGenerator: Claude writes the answer under a strict citation contract; if the
  verifier rejects it, we retry ONCE with the verifier's feedback (self-correction loop).
"""
from __future__ import annotations

import re
from typing import List, Optional

from .citations import NOT_FOUND, format_context, split_sentences
from .schema import ScoredChunk
from .text import tokenize

SYSTEM_PROMPT = f"""You answer employee questions using ONLY the numbered context passages \
from internal Slack, Jira, Confluence and email.

Rules:
- End every sentence with the marker(s) of the passage(s) that support it, e.g. [S2] or [S1][S3].
- Never cite a passage number that is not in the context.
- If passages conflict, prefer the most recent / authoritative one and say so.
- If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise: at most 4 sentences. No preamble."""


_HEADER = re.compile(r"^(\[\w+\] .*|From:.*|To:.*|Subject:.*|Summary:.*|Status:.*)$")


class ExtractiveGenerator:
    def __init__(self, min_overlap: float = 0.4):
        # Abstain unless some retrieved chunk covers enough of the question's content words.
        # This is what makes "What is the parental leave policy?" refuse instead of
        # answering with the PTO policy just because both mention "policy".
        self.min_overlap = min_overlap

    def generate(self, question: str, chunks: List[ScoredChunk], feedback: Optional[str] = None) -> str:
        q = set(tokenize(question))
        best_chunk = max((len(q & set(tokenize(c.chunk.text))) / max(len(q), 1) for c in chunks), default=0.0)
        if best_chunk < self.min_overlap:
            return NOT_FOUND
        scored = []
        for i, c in enumerate(chunks, start=1):
            title = set(tokenize(c.chunk.title))   # "Root cause: ..." only matches "OPS-1423" via its ticket title
            lines = [ln for ln in c.chunk.text.split("\n") if ln.strip() and not _HEADER.match(ln.strip())]
            for sent in (s for ln in lines for s in split_sentences(ln)):
                overlap = len(q & (set(tokenize(sent)) | title)) / max(len(q), 1)
                if overlap > 0:
                    scored.append((overlap - 0.02 * i, sent.rstrip(". "), i))  # tie-break: higher-ranked chunk
        if not scored:
            return NOT_FOUND
        scored.sort(key=lambda x: -x[0])
        best = scored[0][0]
        picked = [s for s in scored[:3] if s[0] >= 0.75 * best]
        return " ".join(f"{sent}. [S{i}]" for _, sent, i in picked)


class ClaudeGenerator:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low"):
        import anthropic  # optional dependency
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY / `ant auth login` profile
        self.model, self.effort = model, effort

    def generate(self, question: str, chunks: List[ScoredChunk], feedback: Optional[str] = None) -> str:
        user = f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"
        if feedback:
            user += f"\n\nYour previous answer failed citation checks:\n{feedback}\nRewrite it."
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # if a safety classifier declines, re-run on the recommended fallback model
                messages=[{"role": "user", "content": user}],
            )
        except self.anthropic.RateLimitError:
            raise  # let the API layer return 429 so clients back off (the SDK already retried twice)
        except self.anthropic.APIStatusError as e:
            raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from e
        if resp.stop_reason == "refusal":
            return NOT_FOUND
        return "".join(b.text for b in resp.content if b.type == "text").strip()


def make_generator(name: str, model: str, effort: str):
    if name == "claude":
        return ClaudeGenerator(model, effort)
    return ExtractiveGenerator()
