"""Turn the conversation history into (1) an ordered event list and (2) the facts the gate may rely on.

The gate never queries the database on its own. It only trusts what is *evidenced in the trajectory*:
records returned by earlier read tools. That keeps every approval explainable ("approved because the
reservation shown at step 4 was created 9 hours ago") and makes the agent look things up before it acts,
which is what the policies require anyway.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def _get(block: Any, key: str, default=None):
    return block.get(key, default) if isinstance(block, dict) else getattr(block, key, default)


def _blocks(content) -> list:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content or [])


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(_get(b, "text", "") for b in _blocks(content) if _get(b, "type") == "text")


@dataclass
class Event:
    kind: str                       # user_text | assistant_text | tool_call | tool_result
    text: str = ""
    tool_id: str = ""
    name: str = ""
    args: dict = field(default_factory=dict)
    is_error: bool = False


def events_from_history(messages: List[dict]) -> List[Event]:
    events: List[Event] = []
    for m in messages:
        role = _get(m, "role")
        for b in _blocks(_get(m, "content")):
            t = _get(b, "type")
            if t == "text" and _get(b, "text", "").strip():
                events.append(Event("user_text" if role == "user" else "assistant_text", text=_get(b, "text")))
            elif t == "tool_use":
                events.append(Event("tool_call", tool_id=_get(b, "id"), name=_get(b, "name"),
                                    args=dict(_get(b, "input") or {})))
            elif t == "tool_result":
                events.append(Event("tool_result", tool_id=_get(b, "tool_use_id"),
                                    text=_result_text(_get(b, "content")), is_error=bool(_get(b, "is_error"))))
    return events


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text.strip()


@dataclass
class Evidence:
    """Latest observed version of every record, keyed by id."""
    users: Dict[str, dict] = field(default_factory=dict)          # airline / retail
    reservations: Dict[str, dict] = field(default_factory=dict)   # airline
    flight_status: Dict[Tuple[str, str], str] = field(default_factory=dict)
    orders: Dict[str, dict] = field(default_factory=dict)         # retail
    products: Dict[str, dict] = field(default_factory=dict)
    authenticated_user: Optional[str] = None
    customers: Dict[str, dict] = field(default_factory=dict)      # telecom
    bills: Dict[str, dict] = field(default_factory=dict)
    lines: Dict[str, dict] = field(default_factory=dict)
    successful_writes: List[Tuple[str, dict]] = field(default_factory=list)
    user_texts: List[str] = field(default_factory=list)


def _absorb_record(ev: Evidence, obj: Any) -> None:
    """Route any record-shaped JSON to the right bucket (read results AND write results update state)."""
    if isinstance(obj, list):
        for x in obj:
            _absorb_record(ev, x)
        return
    if not isinstance(obj, dict):
        return
    if "reservation_id" in obj and "flights" in obj:
        ev.reservations[obj["reservation_id"]] = obj
    elif "order_id" in obj and "items" in obj:
        ev.orders[obj["order_id"]] = obj
    elif "product_id" in obj and "variants" in obj:
        ev.products[obj["product_id"]] = obj
    elif "bill_id" in obj and "status" in obj:
        ev.bills[obj["bill_id"]] = obj
    elif "line_id" in obj and "contract_end_date" in obj:
        ev.lines[obj["line_id"]] = obj
    elif "customer_id" in obj and "line_ids" in obj:
        ev.customers[obj["customer_id"]] = obj
    elif "user_id" in obj and "payment_methods" in obj:
        ev.users[obj["user_id"]] = obj


def build_evidence(events: List[Event], write_tools: set) -> Evidence:
    ev = Evidence()
    calls: Dict[str, Event] = {}
    for e in events:
        if e.kind == "user_text":
            ev.user_texts.append(e.text)
        elif e.kind == "tool_call":
            calls[e.tool_id] = e
        elif e.kind == "tool_result" and e.tool_id in calls and not e.is_error:
            call = calls[e.tool_id]
            data = _parse(e.text)
            if call.name in ("find_user_id_by_email", "find_user_id_by_name_zip") and isinstance(data, str):
                ev.authenticated_user = data.strip('"')
            elif call.name == "get_flight_status" and isinstance(data, str):
                ev.flight_status[(call.args.get("flight_number", ""), call.args.get("date", ""))] = data.strip('"')
            else:
                _absorb_record(ev, data)
            if call.name in write_tools:
                ev.successful_writes.append((call.name, call.args))
    return ev
