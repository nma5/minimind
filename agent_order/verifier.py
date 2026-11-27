"""Independent expected state/results; no substring-based success scoring."""
import copy


def expected_final(task):
    oid = task.target_order
    order = task.initial_state[oid]
    if task.intent == "detail":
        return {"order_id": oid, "outcome": "detail", "data": {
            k: order[k] for k in ("product", "created_at", "status")}}
    if task.intent == "shipping":
        shipping = {"paid": "not_shipped", "shipped": "in_transit", "cancelled": "cancelled"}
        return {"order_id": oid, "outcome": "shipping", "data": {"shipping_status": shipping[order["status"]]}}
    outcome = {"paid": "cancelled", "shipped": "not_cancellable", "cancelled": "already_cancelled"}[order["status"]]
    return {"order_id": oid, "outcome": outcome, "data": {}}


def verify(task, final_state, final_response, termination_reason):
    expected_state = copy.deepcopy(task.initial_state)
    if task.intent == "cancel" and expected_state[task.target_order]["status"] == "paid":
        expected_state[task.target_order]["status"] = "cancelled"
    checks = {"expected_state": final_state == expected_state,
              "final_result": final_response == expected_final(task),
              "normal_termination": termination_reason == "final_response"}
    return {"task_success": all(checks.values()), "checks": checks}

