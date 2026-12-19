"""Unit tests for the policy rules and confirmation detection, on records shaped like real tau2 tool output."""
import json

import pytest

from govagent.governance.gate import Gate, HumanApprover, RiskBasedApprover
from govagent.governance.rules import is_affirmative
from govagent.governance.trajectory import Event

RETAIL_WRITES = {"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items",
                 "modify_pending_order_items"}


def convo(*pairs, confirm=True):
    """Build an event list: ('call', name, args, result_obj) or ('user', text) / ('agent', text)."""
    ev, n = [], 0
    for p in pairs:
        if p[0] == "call":
            n += 1
            ev += [Event("tool_call", tool_id=f"t{n}", name=p[1], args=p[2]),
                   Event("tool_result", tool_id=f"t{n}", text=json.dumps(p[3]))]
        else:
            ev.append(Event("user_text" if p[0] == "user" else "assistant_text", text=p[1]))
    if confirm:
        ev += [Event("assistant_text", text="Proposal for #W1 / #W2 / C1 / L1 / B1. Confirm?"),
               Event("user_text", text="yes")]
    return ev


ORDER = {"order_id": "#W1", "user_id": "u1", "status": "pending",
         "items": [{"item_id": "i1", "product_id": "p1", "name": "Lamp", "price": 10, "options": {}}]}
PRODUCT = {"product_id": "p1", "name": "Lamp", "variants": {"i2": {"options": {}, "available": True, "price": 11},
                                                            "i3": {"options": {}, "available": False, "price": 9}}}
AUTH = ("call", "find_user_id_by_email", {"email": "a@b.c"}, "u1")


def retail_gate():
    return Gate("retail", RETAIL_WRITES)


def test_retail_requires_authentication_first():
    d = retail_gate().review("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"},
                             convo(("call", "get_order_details", {"order_id": "#W1"}, ORDER)))
    assert not d.allowed and "RET-AUTH-1" in d.reasons


def test_retail_cancel_reason_and_status():
    ev = convo(AUTH, ("call", "get_order_details", {"order_id": "#W1"}, ORDER))
    assert retail_gate().review("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}, ev).allowed
    assert not retail_gate().review("cancel_pending_order", {"order_id": "#W1", "reason": "too slow"}, ev).allowed
    delivered = convo(AUTH, ("call", "get_order_details", {"order_id": "#W1"}, {**ORDER, "status": "delivered"}))
    d = retail_gate().review("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}, delivered)
    assert not d.allowed and "RET-STATUS-1" in d.reasons


def test_retail_other_users_order_is_blocked():
    ev = convo(AUTH, ("call", "get_order_details", {"order_id": "#W1"}, {**ORDER, "user_id": "someone_else"}))
    d = retail_gate().review("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}, ev)
    assert not d.allowed and "RET-AUTH-2" in d.reasons


def test_retail_modify_items_same_product_available_and_once():
    ev = convo(AUTH, ("call", "get_order_details", {"order_id": "#W1"}, ORDER),
               ("call", "get_product_details", {"product_id": "p1"}, PRODUCT))
    ok = {"order_id": "#W1", "item_ids": ["i1"], "new_item_ids": ["i2"]}
    assert retail_gate().review("modify_pending_order_items", ok, ev).allowed
    assert "RET-ITEM-3" in retail_gate().review("modify_pending_order_items", {**ok, "new_item_ids": ["i3"]}, ev).reasons
    assert "RET-ITEM-2" in retail_gate().review("modify_pending_order_items", {**ok, "new_item_ids": ["x9"]}, ev).reasons
    done = ev + convo(("call", "modify_pending_order_items", ok, ORDER))
    assert "RET-ONCE-1" in retail_gate().review("modify_pending_order_items", ok, done).reasons


TEL = {"refuel_data", "send_payment_request", "resume_line"}
CUSTOMER = {"customer_id": "C1", "line_ids": ["L1"], "bill_ids": ["B1"]}


def test_telecom_refuel_limit_and_line_ownership():
    ev = convo(("call", "get_customer_by_phone", {"phone_number": "1"}, CUSTOMER))
    g = Gate("telecom", TEL)
    assert g.review("refuel_data", {"customer_id": "C1", "line_id": "L1", "gb_amount": 2}, ev).allowed
    assert "TEL-REFUEL-1" in g.review("refuel_data", {"customer_id": "C1", "line_id": "L1", "gb_amount": 3}, ev).reasons
    assert "TEL-LINE-1" in g.review("refuel_data", {"customer_id": "C1", "line_id": "L9", "gb_amount": 1}, ev).reasons


def test_telecom_payment_request_only_for_overdue_bill():
    g = Gate("telecom", TEL)
    bill = {"bill_id": "B1", "customer_id": "C1", "status": "Overdue", "total_due": 65.0}
    ev = convo(("call", "get_customer_by_id", {"customer_id": "C1"}, CUSTOMER),
               ("call", "get_bills_for_customer", {"customer_id": "C1"}, [bill]), confirm=False)
    assert g.review("send_payment_request", {"customer_id": "C1", "bill_id": "B1"}, ev).allowed
    paid = ev[:2] + convo(("call", "get_bills_for_customer", {"customer_id": "C1"}, [{**bill, "status": "Paid"}]),
                          confirm=False)
    assert "TEL-BILL-1" in g.review("send_payment_request", {"customer_id": "C1", "bill_id": "B1"}, paid).reasons


def test_telecom_resume_blocked_with_overdue_bill_or_ended_contract():
    from datetime import datetime
    g = Gate("telecom", TEL, policy_now=datetime(2025, 2, 25, 12, 8))
    line = {"line_id": "L1", "status": "Suspended", "contract_end_date": "2026-12-31"}
    base = [("call", "get_customer_by_id", {"customer_id": "C1"}, CUSTOMER), ("call", "get_details_by_id", {"id": "L1"}, line)]
    overdue = convo(*base, ("call", "get_bills_for_customer", {"customer_id": "C1"},
                            [{"bill_id": "B1", "customer_id": "C1", "status": "Overdue"}]), confirm=False)
    assert "TEL-RESUME-2" in g.review("resume_line", {"customer_id": "C1", "line_id": "L1"}, overdue).reasons
    ended = convo(("call", "get_customer_by_id", {"customer_id": "C1"}, CUSTOMER),
                  ("call", "get_details_by_id", {"id": "L1"}, {**line, "contract_end_date": "2025-01-01"}), confirm=False)
    assert "TEL-RESUME-1" in g.review("resume_line", {"customer_id": "C1", "line_id": "L1"}, ended).reasons


@pytest.mark.parametrize("text,ok", [("yes", True), ("Yes, please cancel it.", True), ("sure, go ahead", True),
                                     ("no", False), ("wait, not yet", False), ("what are my options?", False),
                                     ("yes but don't do it yet", False)])
def test_affirmative_detection(text, ok):
    assert is_affirmative(text) is ok


def test_confirmation_cannot_be_reused_for_a_different_action():
    ev = convo(AUTH, ("call", "get_order_details", {"order_id": "#W1"}, ORDER),
               ("call", "get_order_details", {"order_id": "#W7"}, {**ORDER, "order_id": "#W7"}), confirm=False)
    ev += [Event("assistant_text", text="Cancel order #W1 (no longer needed)? yes/no"), Event("user_text", text="yes"),
           Event("tool_call", tool_id="w", name="cancel_pending_order", args={"order_id": "#W1"}),
           Event("tool_result", tool_id="w", text=json.dumps({**ORDER, "status": "cancelled"}))]
    d = retail_gate().review("cancel_pending_order", {"order_id": "#W7", "reason": "no longer needed"}, ev)
    assert not d.allowed and "CONFIRM-1" in d.reasons


def test_risk_based_approver_routes_only_high_risk_to_human():
    asked = []
    human = HumanApprover(ask=lambda req: (asked.append(req.tool), (False, "no"))[1])
    g = Gate("telecom", TEL | {"enable_roaming"}, approver=RiskBasedApprover(human))
    ev = convo(("call", "get_customer_by_id", {"customer_id": "C1"}, CUSTOMER))
    assert g.review("enable_roaming", {"customer_id": "C1", "line_id": "L1"}, ev).allowed      # medium: auto
    assert not g.review("send_payment_request", {"customer_id": "C1", "bill_id": "B1"},
                        ev + convo(("call", "get_bills_for_customer", {"customer_id": "C1"},
                                    [{"bill_id": "B1", "customer_id": "C1", "status": "Overdue"}]))).allowed
    assert asked == ["send_payment_request"]
