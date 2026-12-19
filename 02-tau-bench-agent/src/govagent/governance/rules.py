"""Deterministic pre-execution checks, one function per write tool, each tied to a sentence in the policy.

The tau2 policies say it outright: "The API does not check that cancellation rules are met, so the agent
must make sure the rules apply before calling the API!" These checks are that guarantee, enforced in
code instead of hoped for in the prompt.

Every check returns Check(rule_id, ok, severity, message). severity "block" stops the call; "warn" is
recorded in the trace and shown to a human approver but never blocks on its own.
Rules only use facts evidenced in the trajectory (see trajectory.py). Missing evidence for a hard rule
is itself a block: "look it up first" is always a recoverable instruction for the agent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional

from .trajectory import Evidence, Event


@dataclass
class Check:
    rule_id: str
    ok: bool
    message: str
    severity: str = "block"     # block | warn


def _ok(rule_id: str, message: str) -> Check:
    return Check(rule_id, True, message)


def _fail(rule_id: str, message: str, severity: str = "block") -> Check:
    return Check(rule_id, False, message, severity)


# --------------------------------------------------------------------------- explicit confirmation
# Which write tools the policy says need "explicit user confirmation (yes)" before they run.
CONFIRMATION_REQUIRED: Dict[str, set] = {
    "airline": {"book_reservation", "update_reservation_flights", "update_reservation_baggages",
                "update_reservation_passengers", "cancel_reservation"},
    "retail": {"cancel_pending_order", "modify_pending_order_address", "modify_pending_order_items",
               "modify_pending_order_payment", "modify_user_address", "return_delivered_order_items",
               "exchange_delivered_order_items"},
    "telecom": {"refuel_data"},
}

_AFFIRM = re.compile(r"\b(yes|yeah|yep|yup|sure|confirm(ed|s)?|correct|go ahead|proceed|please do|do it|"
                     r"sounds good|that'?s (right|correct|fine)|absolutely|of course|ok(ay)?|please (cancel|book|"
                     r"change|update|return|exchange|modify|go))\b", re.I)
_NEGATE = re.compile(r"^\s*no\b|\b(don'?t|do not|not yet|wait|hold on|hold off|never ?mind|stop)\b", re.I)
_ID_KEYS = ("reservation_id", "order_id", "line_id", "bill_id", "customer_id", "item_ids", "new_item_ids",
            "flights", "gb_amount", "payment_method_id", "payment_id")


def is_affirmative(text: str) -> bool:
    return bool(_AFFIRM.search(text)) and not _NEGATE.search(text)


def _identifiers(args: dict) -> List[str]:
    vals: List[str] = []
    for k in _ID_KEYS:
        v = args.get(k)
        if isinstance(v, list):
            vals += [str(x.get("flight_number")) if isinstance(x, dict) else str(x) for x in v]
        elif v not in (None, ""):
            vals.append(str(v))
    return [v.lstrip("#") for v in vals if v]


def check_confirmation(domain: str, tool: str, args: dict, events: List[Event], write_tools: set) -> Optional[Check]:
    if tool not in CONFIRMATION_REQUIRED.get(domain, set()):
        return None
    rid = "CONFIRM-1"
    last_user = max((i for i, e in enumerate(events) if e.kind == "user_text"), default=None)
    if last_user is None:
        return _fail(rid, "No user message yet. List the action details and ask the user to confirm (yes).")
    if not is_affirmative(events[last_user].text):
        return _fail(rid, "The user's latest message is not an explicit confirmation. List the exact action "
                          "details and ask the user to reply 'yes' before calling this tool.")
    proposal = next((events[i].text for i in range(last_user - 1, -1, -1) if events[i].kind == "assistant_text"), "")
    ids = _identifiers(args)
    mentioned = (not ids) or any(v.lower() in proposal.lower() for v in ids)
    used_since = sum(1 for e in events[last_user:] if e.kind == "tool_call" and e.name in write_tools)
    if used_since and not mentioned:
        return _fail(rid, "That confirmation was already used for an earlier action and this action's details "
                          "were not part of what the user confirmed. Ask again for this action.")
    if not mentioned:
        return Check(rid, True, "User confirmed, but the proposal did not repeat this action's identifiers.", "warn")
    return _ok(rid, "User explicitly confirmed the listed action.")


# --------------------------------------------------------------------------- helpers
def _now(policy_now: Optional[datetime]) -> datetime:
    return policy_now or datetime.now()


def _date(s: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except (ValueError, TypeError):
            continue
    return None


_HEALTH_WEATHER = re.compile(r"\b(sick|ill|illness|health|medical|hospital|injur\w*|surgery|doctor|weather|storm|"
                             r"snow|hurricane|flood|unwell|fever|covid|emergency)\b", re.I)


# --------------------------------------------------------------------------- airline
def _reservation(ev: Evidence, args: dict, rid: str):
    res = ev.reservations.get(args.get("reservation_id", ""))
    if res is None:
        return None, _fail(rid, f"Reservation {args.get('reservation_id')} has not been looked up in this "
                                "conversation. Call get_reservation_details first.")
    return res, None


def air_cancel(args, ev: Evidence, now) -> List[Check]:
    res, miss = _reservation(ev, args, "AIR-CANCEL-0")
    if miss:
        return [miss]
    checks = []
    today = _now(now).date()
    flown = [f for f in res["flights"] if (_date(f["date"]) and _date(f["date"]).date() < today)
             or ev.flight_status.get((f["flight_number"], f["date"]), "").lower() in ("landed", "flying")]
    checks.append(_fail("AIR-CANCEL-1", "Part of this trip has already been flown. Policy: the agent cannot "
                        "cancel; transfer to a human agent.") if flown else
                  _ok("AIR-CANCEL-1", "No segment flown yet."))
    created = _date(res.get("created_at", ""))
    within_24h = bool(created and _now(now) - created <= timedelta(hours=24))
    business = res.get("cabin") == "business"
    airline_cancelled = any(ev.flight_status.get((f["flight_number"], f["date"]), "").lower() == "cancelled"
                            for f in res["flights"])
    insured_reason = res.get("insurance") == "yes" and any(_HEALTH_WEATHER.search(t) for t in ev.user_texts)
    reasons = [n for n, ok in (("booked within 24h", within_24h), ("business cabin", business),
                               ("flight cancelled by airline", airline_cancelled),
                               ("insurance + health/weather reason", insured_reason)) if ok]
    if reasons:
        checks.append(_ok("AIR-CANCEL-2", "Eligible: " + ", ".join(reasons)))
    else:
        checks.append(_fail("AIR-CANCEL-2", "Not eligible for cancellation: booked more than 24h ago, not "
                            "business, no airline cancellation evidenced, and no insurance-covered (health or "
                            "weather) reason. Policy: deny the request."))
    return checks


def air_update_flights(args, ev, now) -> List[Check]:
    res, miss = _reservation(ev, args, "AIR-MOD-0")
    if miss:
        return [miss]
    old = {(f["flight_number"], f["date"]) for f in res["flights"]}
    new = {(f.get("flight_number"), f.get("date")) for f in args.get("flights", [])}
    checks = []
    if res.get("cabin") == "basic_economy" and new != old:
        checks.append(_fail("AIR-MOD-1", "Basic economy flights cannot be modified (cabin may change, flights may not)."))
    else:
        checks.append(_ok("AIR-MOD-1", "Flight change allowed for this cabin."))
    if new == old and args.get("cabin") != res.get("cabin"):
        flown = [f for f in res["flights"] if _date(f["date"]) and _date(f["date"]).date() < _now(now).date()]
        if flown:
            checks.append(_fail("AIR-MOD-2", "Cabin cannot be changed after a segment has been flown."))
    checks += _payment_in_profile(ev, res.get("user_id"), [args.get("payment_id")], "AIR-PAY-1")
    return checks


def air_update_baggages(args, ev, now) -> List[Check]:
    res, miss = _reservation(ev, args, "AIR-BAG-0")
    if miss:
        return [miss]
    if args.get("total_baggages", 0) < res.get("total_baggages", 0):
        return [_fail("AIR-BAG-1", "Checked bags can be added but not removed.")]
    return [_ok("AIR-BAG-1", "Bag count does not decrease.")] + \
        _payment_in_profile(ev, res.get("user_id"), [args.get("payment_id")], "AIR-PAY-1")


def air_update_passengers(args, ev, now) -> List[Check]:
    res, miss = _reservation(ev, args, "AIR-PAX-0")
    if miss:
        return [miss]
    if len(args.get("passengers", [])) != len(res.get("passengers", [])):
        return [_fail("AIR-PAX-1", "The number of passengers cannot change (even a human agent cannot).")]
    return [_ok("AIR-PAX-1", "Passenger count unchanged.")]


def air_book(args, ev, now) -> List[Check]:
    checks = []
    pax = args.get("passengers", [])
    checks.append(_fail("AIR-BOOK-1", "At most five passengers per reservation.") if len(pax) > 5
                  else _ok("AIR-BOOK-1", f"{len(pax)} passenger(s)."))
    ids = [p.get("payment_id", "") for p in args.get("payment_methods", [])]
    n = {k: sum(1 for i in ids if i.startswith(k)) for k in ("certificate", "credit_card", "gift_card")}
    if n["certificate"] > 1 or n["credit_card"] > 1 or n["gift_card"] > 3:
        checks.append(_fail("AIR-BOOK-2", "Payment limits: at most 1 certificate, 1 credit card, 3 gift cards."))
    checks += _payment_in_profile(ev, args.get("user_id"), ids, "AIR-PAY-1")
    return checks


def air_certificate(args, ev, now) -> List[Check]:
    user = ev.users.get(args.get("user_id", ""))
    if user is None:
        return [_fail("AIR-COMP-0", "Look up the user (get_user_details) and confirm the facts before compensating.")]
    member = user.get("membership") in ("silver", "gold")
    user_res = [r for r in ev.reservations.values() if r.get("user_id") == user.get("user_id")]
    insured_or_business = any(r.get("insurance") == "yes" or r.get("cabin") == "business" for r in user_res)
    if not (member or insured_or_business):
        return [_fail("AIR-COMP-1", "Only silver/gold members, insured travellers, or business flyers can be "
                                    "compensated. Policy: do not compensate.")]
    checks = [_ok("AIR-COMP-1", "User is eligible for a goodwill certificate.")]
    if not any(re.search(r"compensat|certificate|voucher|refund|credit", t, re.I) for t in ev.user_texts):
        checks.append(_fail("AIR-COMP-2", "Policy: do not proactively offer compensation unless the user asks for it."))
    return checks


def _payment_in_profile(ev: Evidence, user_id, payment_ids, rid) -> List[Check]:
    payment_ids = [p for p in payment_ids if p]
    if not payment_ids:
        return []
    user = ev.users.get(user_id or "")
    if user is None:
        return [_fail(rid, "Look up the user's profile first: payment methods must already be in it.")]
    missing = [p for p in payment_ids if p not in user.get("payment_methods", {})]
    if missing:
        return [_fail(rid, f"Payment method(s) {missing} are not in the user's profile.")]
    return [_ok(rid, "Payment method is on file.")]


# --------------------------------------------------------------------------- retail
def _ret_order(args, ev: Evidence, need_status: Optional[str]) -> List[Check]:
    checks = []
    if not ev.authenticated_user:
        return [_fail("RET-AUTH-1", "Authenticate the user first (find_user_id_by_email or "
                                    "find_user_id_by_name_zip), even if they gave a user id.")]
    checks.append(_ok("RET-AUTH-1", f"Authenticated as {ev.authenticated_user}."))
    if "order_id" not in args:
        return checks
    order = ev.orders.get(args["order_id"])
    if order is None:
        return checks + [_fail("RET-ORDER-0", f"Order {args['order_id']} has not been looked up. Check its status "
                                              "with get_order_details before acting.")]
    if order.get("user_id") != ev.authenticated_user:
        checks.append(_fail("RET-AUTH-2", "This order belongs to a different user. Only the authenticated "
                                          "user's orders can be changed."))
    status = str(order.get("status", "")).lower()
    if need_status and status != need_status:
        checks.append(_fail("RET-STATUS-1", f"Order status is '{order.get('status')}', but this action needs "
                                            f"'{need_status}'."))
    elif need_status:
        checks.append(_ok("RET-STATUS-1", f"Order is {status}."))
    return checks


def _once_per_order(tool, args, ev: Evidence) -> List[Check]:
    if any(n == tool and a.get("order_id") == args.get("order_id") for n, a in ev.successful_writes):
        return [_fail("RET-ONCE-1", f"{tool} can only be called once per order, and it already ran for this order.")]
    return []


def _same_product(args, ev: Evidence) -> List[Check]:
    order = ev.orders.get(args.get("order_id", ""))
    if not order:
        return []
    by_item = {i["item_id"]: i for i in order.get("items", [])}
    checks = []
    for old, new in zip(args.get("item_ids", []), args.get("new_item_ids", [])):
        item = by_item.get(old)
        if item is None:
            checks.append(_fail("RET-ITEM-1", f"Item {old} is not in order {order['order_id']}."))
            continue
        product = ev.products.get(item["product_id"])
        if product is None:
            checks.append(Check("RET-ITEM-2", True, f"Product {item['product_id']} not looked up; could not verify "
                                                    f"{new} is the same product and available.", "warn"))
            continue
        variant = product.get("variants", {}).get(new)
        if variant is None:
            checks.append(_fail("RET-ITEM-2", f"New item {new} is not an option of the same product "
                                              f"({product.get('name')}). Product type cannot change."))
        elif not variant.get("available", False):
            checks.append(_fail("RET-ITEM-3", f"New item {new} is not available."))
    if len(args.get("item_ids", [])) != len(args.get("new_item_ids", [])):
        checks.append(_fail("RET-ITEM-4", "item_ids and new_item_ids must have the same length."))
    return checks or [_ok("RET-ITEM-2", "New items are available options of the same products.")]


def _ret_payment(args, ev: Evidence) -> List[Check]:
    pid = args.get("payment_method_id")
    user = ev.users.get(ev.authenticated_user or "")
    if not pid or user is None:
        return []
    if pid not in user.get("payment_methods", {}):
        return [_fail("RET-PAY-1", f"Payment method {pid} is not in the user's profile.")]
    return [_ok("RET-PAY-1", "Payment method is on file.")]


def ret_cancel(args, ev, now):
    checks = _ret_order(args, ev, "pending")
    if args.get("reason") not in ("no longer needed", "ordered by mistake"):
        checks.append(_fail("RET-CANCEL-1", "Cancellation reason must be 'no longer needed' or 'ordered by mistake'."))
    return checks


def ret_modify_items(args, ev, now):
    return (_ret_order(args, ev, "pending") + _once_per_order("modify_pending_order_items", args, ev)
            + _same_product(args, ev) + _ret_payment(args, ev))


def ret_exchange(args, ev, now):
    return (_ret_order(args, ev, "delivered") + _once_per_order("exchange_delivered_order_items", args, ev)
            + _same_product(args, ev) + _ret_payment(args, ev))


def ret_return(args, ev, now):
    return _ret_order(args, ev, "delivered") + _ret_payment(args, ev)


def ret_modify_pending(args, ev, now):
    return _ret_order(args, ev, "pending") + _ret_payment(args, ev)


def ret_modify_user_address(args, ev, now):
    checks = _ret_order(args, ev, None)
    if ev.authenticated_user and args.get("user_id") != ev.authenticated_user:
        checks.append(_fail("RET-AUTH-2", "You can only change the authenticated user's own address."))
    return checks


# --------------------------------------------------------------------------- telecom
def _tel_customer(args, ev: Evidence) -> List[Check]:
    cid = args.get("customer_id")
    if cid not in ev.customers:
        return [_fail("TEL-ID-1", "Identify the customer first (get_customer_by_phone / _by_id / _by_name).")]
    checks = [_ok("TEL-ID-1", f"Customer {cid} identified.")]
    lid = args.get("line_id")
    if lid and lid not in ev.customers[cid].get("line_ids", []):
        checks.append(_fail("TEL-LINE-1", f"Line {lid} does not belong to customer {cid}."))
    return checks


def tel_refuel(args, ev, now):
    checks = _tel_customer(args, ev)
    gb = float(args.get("gb_amount", 0) or 0)
    checks.append(_ok("TEL-REFUEL-1", f"{gb} GB within the 2 GB limit.") if 0 < gb <= 2
                  else _fail("TEL-REFUEL-1", "Refuel amount must be more than 0 and at most 2 GB."))
    return checks


def tel_payment_request(args, ev, now):
    checks = _tel_customer(args, ev)
    bill = ev.bills.get(args.get("bill_id", ""))
    if bill is None:
        return checks + [_fail("TEL-BILL-0", "Check the bill status (get_bills_for_customer) before sending a "
                                             "payment request. The tool does not check it is overdue.")]
    if str(bill.get("status", "")).lower() != "overdue":
        checks.append(_fail("TEL-BILL-1", f"Bill status is '{bill.get('status')}'. Only overdue bills get a "
                                          "payment request."))
    awaiting = [b for b in ev.bills.values() if b.get("customer_id") == args.get("customer_id")
                and "awaiting" in str(b.get("status", "")).lower()]
    if awaiting:
        checks.append(_fail("TEL-BILL-2", "The customer already has a bill awaiting payment (only one allowed)."))
    return checks


def tel_resume(args, ev, now):
    checks = _tel_customer(args, ev)
    line = ev.lines.get(args.get("line_id", ""))
    if line is None:
        return checks + [_fail("TEL-RESUME-0", "Check the line details (get_details_by_id) before resuming it.")]
    end = _date(line.get("contract_end_date") or "")
    if end and end.date() < _now(now).date():
        checks.append(_fail("TEL-RESUME-1", "The line's contract has ended. Policy: do not lift the suspension."))
    overdue = [b for b in ev.bills.values() if b.get("customer_id") == args.get("customer_id")
               and str(b.get("status", "")).lower() == "overdue"]
    if overdue:
        checks.append(_fail("TEL-RESUME-2", "The customer still has overdue bills. Lift the suspension only "
                                            "after they are paid."))
    return checks


def tel_generic(args, ev, now):
    return _tel_customer(args, ev)


RULES: Dict[str, Dict[str, Callable]] = {
    "airline": {"cancel_reservation": air_cancel, "update_reservation_flights": air_update_flights,
                "update_reservation_baggages": air_update_baggages,
                "update_reservation_passengers": air_update_passengers, "book_reservation": air_book,
                "send_certificate": air_certificate},
    "retail": {"cancel_pending_order": ret_cancel, "modify_pending_order_items": ret_modify_items,
               "modify_pending_order_address": ret_modify_pending, "modify_pending_order_payment": ret_modify_pending,
               "return_delivered_order_items": ret_return, "exchange_delivered_order_items": ret_exchange,
               "modify_user_address": ret_modify_user_address},
    "telecom": {"refuel_data": tel_refuel, "send_payment_request": tel_payment_request, "resume_line": tel_resume,
                "suspend_line": tel_generic, "enable_roaming": tel_generic, "disable_roaming": tel_generic},
}

# Irreversible or money-moving actions: what "human_on_risk" escalates to a person.
HIGH_RISK = {"cancel_reservation", "book_reservation", "update_reservation_flights", "send_certificate",
             "cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items",
             "modify_pending_order_items", "suspend_line", "send_payment_request"}
