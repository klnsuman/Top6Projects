"""LLM access for the agents: a local Ollama model by default, plus a scripted fake for tests.

Data-use guard (PhysioNet, Sept 2025): credentialed MIMIC text may not be sent to third-party services
unless they have verified zero data retention, no training use and no human review; PhysioNet recommends
local models. So the client refuses, in code, to talk to anything but this machine, and refuses Ollama's
"-cloud" models, which forward prompts to Ollama's servers even though the endpoint is localhost.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse

from .confidence import option_probs, summarize

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class DataUseViolation(RuntimeError):
    pass


@dataclass
class CallRecord:
    agent: str
    latency_s: float
    prompt_tokens: int
    output_tokens: int
    ok: bool


@dataclass
class LLMStats:
    calls: List[CallRecord] = field(default_factory=list)

    def summary(self) -> dict:
        by: Dict[str, dict] = {}
        for c in self.calls:
            s = by.setdefault(c.agent, {"calls": 0, "latency_s": 0.0, "prompt_tokens": 0, "output_tokens": 0, "failed": 0})
            s["calls"] += 1
            s["latency_s"] = round(s["latency_s"] + c.latency_s, 2)
            s["prompt_tokens"] += c.prompt_tokens
            s["output_tokens"] += c.output_tokens
            s["failed"] += (not c.ok)
        return by


class OllamaLLM:
    def __init__(self, model: str = None, host: str = None, num_ctx: int = 8192, timeout: float = 300):
        self.model = model or os.getenv("CCODER_MODEL", "qwen3:4b")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        hostname = urlparse(self.host).hostname
        if hostname not in LOCAL_HOSTS:
            raise DataUseViolation(f"Refusing non-local LLM host {self.host!r}: clinical notes stay on this machine.")
        if self.model.endswith("-cloud") or ":cloud" in self.model or "cloud" in self.model.split(":")[-1]:
            raise DataUseViolation(f"Refusing {self.model!r}: Ollama cloud models send prompts off this machine.")
        self.num_ctx, self.timeout = num_ctx, timeout
        self.max_out = {"extractor": 1500, "critic": 300, "navigator": 120}
        self.stats = LLMStats()

    def json(self, agent: str, system: str, user: str, schema: dict) -> Optional[dict]:
        """One structured call. Ollama constrains decoding to `schema`; we still validate keys after."""
        enums = {k: v["enum"] for k, v in schema.get("properties", {}).items()
                 if isinstance(v, dict) and v.get("type") == "string" and v.get("enum")}
        body = {"model": self.model, "stream": False, "think": False, "format": schema,
                "options": {"temperature": 0, "num_ctx": self.num_ctx, "seed": 7,
                            # cap output: schema-constrained decoding can otherwise run on (seen: 4 min on one call)
                            "num_predict": self.max_out.get(agent, 256)},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if enums:   # choices from a fixed set: also return token probabilities so we can measure confidence
            body.update({"logprobs": True, "top_logprobs": 20})
        t0 = time.perf_counter()
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
            parsed = json.loads(out["message"]["content"])
            ok = all(k in parsed for k in schema.get("required", []))
            if ok and enums and out.get("logprobs"):
                conf = {}
                for k, opts in enums.items():
                    pr = option_probs(out["logprobs"], k, opts)
                    if pr and parsed.get(k) in pr:
                        conf[k] = summarize(pr, parsed[k])
                if conf:
                    parsed["_conf"] = conf
            self.stats.calls.append(CallRecord(agent, round(time.perf_counter() - t0, 2),
                                               out.get("prompt_eval_count", 0), out.get("eval_count", 0), ok))
            return parsed if ok else None
        except (OSError, ValueError, KeyError):
            self.stats.calls.append(CallRecord(agent, round(time.perf_counter() - t0, 2), 0, 0, False))
            return None


class FakeLLM:
    """Scripted model for tests: `handler(agent, user_prompt) -> dict`."""

    def __init__(self, handler: Callable[[str, str], Optional[dict]]):
        self.handler = handler
        self.model = "fake"
        self.stats = LLMStats()
        self.prompts: List[tuple] = []

    def json(self, agent: str, system: str, user: str, schema: dict) -> Optional[dict]:
        self.prompts.append((agent, user))
        out = self.handler(agent, user)
        self.stats.calls.append(CallRecord(agent, 0.0, len(user) // 4, 50, out is not None))
        return out
