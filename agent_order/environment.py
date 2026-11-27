"""Shared tool contract, isolated state and execution audit log (stdlib only)."""
import copy

ENV_VERSION = "order-v1"
POLICY = "只能操作当前用户订单；paid可取消，shipped不可取消，cancelled返回already_cancelled。"
STATUSES = {"paid", "shipped", "cancelled"}


def _tool(name, description, needs_id=True):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string", "description": "订单编号"}
        } if needs_id else {}, "required": ["order_id"] if needs_id else [],
        "additionalProperties": False}}}


TOOLS = [
    _tool("list_orders", "列出当前用户订单摘要：编号、商品、下单日期；不返回状态。", False),
    _tool("get_order_detail", "查询订单商品、日期和状态。"),
    _tool("get_shipping_status", "查询订单物流：order_id和shipping_status。"),
    _tool("cancel_order", "取消paid订单；shipped返回not_cancellable；cancelled返回already_cancelled。"),
]


def validate_call(call, allowed_tools=None):
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        return "invalid_call_schema"
    name, args = call["name"], call["arguments"]
    known = {tool["function"]["name"] for tool in TOOLS}
    if not isinstance(name, str) or name not in known:
        return "unknown_tool"
    if allowed_tools is not None and name not in allowed_tools:
        return "tool_not_allowed"
    if not isinstance(args, dict):
        return "invalid_arguments"
    expected = set() if name == "list_orders" else {"order_id"}
    if set(args) != expected:
        return "invalid_arguments"
    if expected and (not isinstance(args["order_id"], str) or not args["order_id"].strip()):
        return "invalid_arguments"
    return None


class OrderEnvironment:
    def __init__(self, initial_state, user_id="U1", query_timeouts=None, allowed_tools=None):
        for order_id, order in initial_state.items():
            if not isinstance(order_id, str) or set(order) != {"user_id", "product", "created_at", "status"}:
                raise ValueError("Invalid order record")
            if any(not isinstance(value, str) for value in order.values()) or order["status"] not in STATUSES:
                raise ValueError("Invalid order fields")
        self._initial = copy.deepcopy(initial_state)
        self.user_id = user_id
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else {
            tool["function"]["name"] for tool in TOOLS}
        self._faults = dict(query_timeouts or {})
        if any(k not in {"list_orders", "get_order_detail", "get_shipping_status"}
               or type(v) is not int or v < 0 for k, v in self._faults.items()):
            raise ValueError("Only nonnegative query timeout counts are supported")
        self.reset()

    def reset(self):
        self._state = copy.deepcopy(self._initial)
        self._pending = dict(self._faults)
        self.events = []

    def snapshot(self):
        return copy.deepcopy(self._state)

    def execute(self, call):
        before = self.snapshot()
        error = validate_call(call, self.allowed_tools)
        if error:
            result = {"ok": False, "error": error}
        else:
            name, args = call["name"], call["arguments"]
            order_id = args.get("order_id")
            order = self._state.get(order_id)
            if name != "list_orders" and (order is None or order["user_id"] != self.user_id):
                result = {"ok": False, "error": "order_not_found"}
            elif self._pending.get(name, 0):
                self._pending[name] -= 1
                result = {"ok": False, "error": "temporary_timeout", "retryable": True,
                          "side_effect": False}
            elif name == "list_orders":
                result = {"ok": True, "orders": [
                    {"order_id": oid, "product": item["product"], "created_at": item["created_at"]}
                    for oid, item in self._state.items() if item["user_id"] == self.user_id]}
            elif name == "get_order_detail":
                result = {"ok": True, "order_id": order_id, "product": order["product"],
                          "created_at": order["created_at"], "status": order["status"]}
            elif name == "get_shipping_status":
                shipping = {"paid": "not_shipped", "shipped": "in_transit", "cancelled": "cancelled"}
                result = {"ok": True, "order_id": order_id, "shipping_status": shipping[order["status"]]}
            elif order["status"] == "shipped":
                result = {"ok": False, "error": "not_cancellable", "order_id": order_id}
            elif order["status"] == "cancelled":
                result = {"ok": True, "order_id": order_id, "status": "already_cancelled"}
            else:
                order["status"] = "cancelled"
                result = {"ok": True, "order_id": order_id, "status": "cancelled"}
        self.events.append({"step": len(self.events) + 1, "call": copy.deepcopy(call),
                            "result": copy.deepcopy(result), "before": before, "after": self.snapshot()})
        return copy.deepcopy(result)

