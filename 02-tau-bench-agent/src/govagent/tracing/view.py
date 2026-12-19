"""Read a spans file and show a trajectory as a tree, in the terminal or as a self-contained HTML page.

    python -m govagent.tracing.view traces/run.spans.jsonl                 # list sessions
    python -m govagent.tracing.view traces/run.spans.jsonl --task 19       # tree for one task
    python -m govagent.tracing.view traces/run.spans.jsonl --task 19 --html out.html

What to look for when debugging a failed task:
  - agent.step  action=tool:...  reasoning.summary   why the model chose that action
  - governance.gate  allowed=False + the failing rule  the call the gate stopped, and why
  - tool.observe  tool.error=True                    the environment rejected a call
  - many agent.step in one turn                      the model is stuck re-planning
"""
from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path

ICON = {"agent.session": "■", "agent.turn": "▸", "agent.step": "◆", "governance.gate": "⛨", "tool.observe": "↩"}


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def sessions(spans):
    return [s for s in spans if s["name"] == "agent.session"]


def label(s) -> str:
    a = s["attributes"]
    n = s["name"]
    if n == "agent.session":
        st = ", ".join(f"{k[6:]}={v}" for k, v in a.items() if k.startswith("stats."))
        return f"session task={a.get('task.id')} domain={a.get('domain')} model={a.get('gen_ai.request.model')} gate={a.get('gate.mode')} | {st}"
    if n == "agent.turn":
        return f"turn {a.get('turn')}  in={a.get('input.kind')} -> out={a.get('output.kind')}"
    if n == "agent.step":
        return (f"step {a.get('step')}  {a.get('action')}  stop={a.get('stop_reason')}  {a.get('latency_ms')}ms  "
                f"in={a.get('usage.input_tokens')}+cache{a.get('usage.cache_read_input_tokens')} out={a.get('usage.output_tokens')}  "
                f"${a.get('cost_usd')}")
    if n == "governance.gate":
        verdict = "ALLOW" if a.get("gate.allowed") else "BLOCK"
        if a.get("gate.would_block") and a.get("gate.allowed"):
            verdict = "ALLOW (shadow: would block)"
        return f"gate {a.get('tool.name')}  {verdict}  risk={a.get('gate.risk')} via={a.get('gate.approver')}"
    if n == "tool.observe":
        return f"result {a.get('tool.name')} ({a.get('tool.kind')})  error={a.get('tool.error')}  {a.get('tool.roundtrip_ms')}ms"
    return f"{n} {s.get('duration_ms')}ms"


def details(s) -> list:
    a, out = s["attributes"], []
    if a.get("reasoning.summary"):
        out.append(f"thinking: {a['reasoning.summary'][:300]}")
    if a.get("output.text"):
        out.append(f"says: {a['output.text'][:300]}")
    if a.get("tool.args"):
        out.append(f"args: {a['tool.args'][:300]}")
    if s["name"] == "governance.gate":
        for c in json.loads(a.get("gate.checks", "[]")):
            mark = "ok  " if c["ok"] else ("warn" if c["sev"] == "warn" else "FAIL")
            out.append(f"{mark} [{c['rule']}] {c['msg']}")
    if a.get("tool.result"):
        out.append(f"result: {a['tool.result'][:300]}")
    return out


def tree(spans, root):
    kids = defaultdict(list)
    for s in spans:
        if s["trace_id"] == root["trace_id"]:
            kids[s["parent_id"]].append(s)
    for v in kids.values():
        v.sort(key=lambda s: s["start_ns"])

    def walk(s, depth):
        yield depth, s
        for c in kids.get(s["span_id"], []):
            yield from walk(c, depth + 1)
    return list(walk(root, 0))


def render_text(rows) -> str:
    lines = []
    for depth, s in rows:
        pad = "  " * depth
        lines.append(f"{pad}{ICON.get(s['name'], '·')} {label(s)}")
        for d in details(s):
            lines.append(f"{pad}    {d}")
    return "\n".join(lines)


def render_html(rows, title) -> str:
    items = []
    for depth, s in rows:
        blocked = s["name"] == "governance.gate" and not s["attributes"].get("gate.allowed")
        cls = "blocked" if blocked else ("err" if s["status"] == "ERROR" else "")
        body = "".join(f"<div class='d'>{html.escape(d)}</div>" for d in details(s))
        items.append(f"<details open style='margin-left:{depth * 18}px' class='{cls}'><summary>"
                     f"{ICON.get(s['name'], '·')} {html.escape(label(s))}</summary>{body}</details>")
    return f"""<!doctype html><meta charset=utf-8><title>{html.escape(title)}</title>
<style>body{{font:13px ui-monospace,Menlo,monospace;margin:24px;color:#222}}summary{{cursor:pointer;padding:2px 0}}
.d{{margin-left:22px;color:#555;white-space:pre-wrap}}.blocked>summary{{color:#b00020;font-weight:600}}
.err>summary{{color:#a15c00}}</style><h3>{html.escape(title)}</h3>{''.join(items)}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spans")
    ap.add_argument("--task")
    ap.add_argument("--html")
    a = ap.parse_args()
    spans = load(a.spans)
    roots = sessions(spans)
    if not a.task:
        for r in roots:
            print(label(r))
        return
    root = next((r for r in roots if r["attributes"].get("task.id") == a.task), None)
    if root is None:
        raise SystemExit(f"no session for task {a.task}")
    rows = tree(spans, root)
    if a.html:
        Path(a.html).write_text(render_html(rows, f"task {a.task} trajectory"))
        print(f"wrote {a.html}")
    else:
        print(render_text(rows))


if __name__ == "__main__":
    main()
