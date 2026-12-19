"""Offline demo (no API key): real tau2 airline tasks 19 and 1, scripted model + customer.
Writes spans + audit log to results/demo_traces/ and renders the task-19 trajectory.

    python -m examples.offline_demo
"""
import os
import shutil
from pathlib import Path

OUT = Path("results/demo_traces")
shutil.rmtree(OUT, ignore_errors=True)
os.environ["GOVAGENT_RUN_NAME"] = "demo"
os.environ.setdefault("ANTHROPIC_API_KEY", "offline-demo")   # the scripted client never sends it

from tests.test_e2e_tau2 import _task1, test_task19_blocks_illegal_change_then_allows_insured_cancellation  # noqa: E402
from govagent.tracing import view  # noqa: E402

test_task19_blocks_illegal_change_then_allows_insured_cancellation(OUT)
_task1(OUT, "enforce")
spans = view.load(OUT / "demo.spans.jsonl")
for task in ("19", "1"):
    root = next(r for r in view.sessions(spans) if r["attributes"]["task.id"] == task)
    rows = view.tree(spans, root)
    (OUT / f"task{task}_trace.txt").write_text(view.render_text(rows))
    (OUT / f"task{task}_trace.html").write_text(view.render_html(rows, f"tau2 airline task {task}"))
print((OUT / "task19_trace.txt").read_text())
