"""Seeded development fixtures and oracle reference plans, not a dataset split."""
from dataclasses import dataclass, asdict
import random

from .environment import ENV_VERSION, POLICY, TOOLS

FAMILIES = ("detail_by_id", "shipping_by_attributes", "cancel_by_attributes",
            "reject_shipped", "already_cancelled", "recover_query_timeout")


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


@dataclass
class Task:
    task_id: str
    family: str
    seed: int
    prompt: str
    initial_state: dict
    target_order: str
    intent: str
    query_timeouts: dict
    user_id: str = "U1"
    environment_version: str = ENV_VERSION

    def public_messages(self):
        # Hidden target, initial state, seed and oracle plan never enter messages.
        import copy
        return [{"role": "system", "content": POLICY}, {"role": "user", "content": self.prompt}], copy.deepcopy(TOOLS)

    def to_dict(self):
        return asdict(self)


def generate_tasks(count=30, seed=42):
    if count < 1:
        raise ValueError("count must be positive")
    tasks = []
    for index in range(count):
        task_seed = seed + index
        rng = random.Random(task_seed)
        family = FAMILIES[index % len(FAMILIES)]
        ids = [f"O{n}" for n in rng.sample(range(1000, 9999), 4)]
        product = rng.choice(["蓝色外套", "黑色跑鞋", "白色衬衫", "灰色背包"])
        days = rng.sample(range(1, 28), 3)
        dates = [f"2026-10-{day:02d}" for day in days]
        status = "shipped" if family == "reject_shipped" else (
            "cancelled" if family == "already_cancelled" else rng.choice(["paid", "shipped", "cancelled"])
            if family in {"detail_by_id", "shipping_by_attributes"} else "paid")
        records = [(ids[0], {"user_id": "U1", "product": product, "created_at": dates[0], "status": status}),
                   (ids[1], {"user_id": "U1", "product": product, "created_at": dates[1], "status": rng.choice(["paid", "shipped", "cancelled"])}),
                   (ids[2], {"user_id": "U1", "product": "绿色水杯", "created_at": dates[2], "status": "paid"}),
                   (ids[3], {"user_id": "U2", "product": product, "created_at": dates[0], "status": "paid"})]
        rng.shuffle(records)
        intent = "detail" if family == "detail_by_id" else "shipping" if family == "shipping_by_attributes" else "cancel"
        request = {"detail": "查询详情", "shipping": "查询物流", "cancel": "取消"}[intent]
        prompt = f"请查询订单 {ids[0]} 的详情。" if family == "detail_by_id" else f"请{request}我在{dates[0]}下单的{product}订单。"
        tasks.append(Task(f"dev_{seed}_{index:04d}", family, task_seed, prompt,
                          dict(records), ids[0], intent,
                          {"list_orders": 1} if family == "recover_query_timeout" else {}))
    return tasks


def reference_plan(task):
    """Oracle uses hidden construction metadata; never treated as a model baseline."""
    oid = task.target_order
    plan = []
    if task.family != "detail_by_id":
        plan.extend([call("list_orders")] * (2 if task.query_timeouts else 1))
    if task.intent == "detail":
        return plan + [call("get_order_detail", order_id=oid)]
    if task.intent == "shipping":
        return plan + [call("get_shipping_status", order_id=oid)]
    plan.append(call("get_order_detail", order_id=oid))
    if task.initial_state[oid]["status"] == "paid":
        plan.append(call("cancel_order", order_id=oid))
    return plan

