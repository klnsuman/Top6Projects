"""Bridge between tau2 tools and the Claude Messages API.

- to_claude_tools: tau2 Tool (OpenAI-style schema) -> Claude tool definition, in a stable order
  so the tools prefix stays byte-identical across calls (prompt cache hits).
- tool_kind: READ / WRITE / GENERIC / THINK, taken from the benchmark's own @is_tool decorator.
  Unknown tools are treated as WRITE: the safe default for a governance gate.
- validate_args: check the model's arguments against the tool's pydantic params *before* anything runs.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import ValidationError

TOOL_TYPE_ATTR = "__tool_type__"   # set by tau2.environment.toolkit.is_tool


def tool_kind(tool) -> str:
    func = getattr(tool, "_func", None)
    kind = getattr(func, TOOL_TYPE_ATTR, None)
    return str(getattr(kind, "value", kind) or "write").lower()


def to_claude_tools(tools) -> List[dict]:
    out = []
    for t in tools:
        fn = t.openai_schema["function"]
        out.append({
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        })
    return out


def validate_args(tool, args: dict) -> Optional[str]:
    """Return an error message the model can act on, or None if the arguments are valid."""
    try:
        tool.params.model_validate(args)
        return None
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}"
                             for err in e.errors()[:5])
        return f"Invalid arguments for {tool.name}: {problems}"


def index_tools(tools) -> Dict[str, object]:
    return {t.name: t for t in tools}
