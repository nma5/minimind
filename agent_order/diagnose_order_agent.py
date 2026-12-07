"""Controlled order-list permutations and target-status interventions; no training."""
import copy
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path

from .environment import OrderEnvironment
from .evaluate import Limits, MiniMindPolicy, run_task
from .protocol import PROTOCOL, ProtocolError, parse_response
from .replay import replay
from .tasks import Task, call
from .verifier import verify


def permuted_tasks(task):
    visible = [k for k, v in task.initial_state.items() if v["user_id"] == task.user_id]
    for index, order in enumerate(itertools.permutations(visible)):
        t = copy.deepcopy(task)
        it = iter(order)
        keys = [next(it) if k in visible else k for k in task.initial_state]
        t.initial_state = {k: t.initial_state[k] for k in keys}
        t.task_id = f"{task.task_id}_perm{index}"
        yield t, list(order).index(task.target_order) + 1


def entity_choice(record, target):
    events = [e for e in record["events"] if e["call"]["name"] != "list_orders"]
    return events[0]["call"]["arguments"].get("order_id") if events else None


def conditional_decision(task, policy):
    """Force read-only correct retrieval, then score ONE model decision, not full success."""
    env = OrderEnvironment(task.initial_state, task.user_id, task.query_timeouts)
    messages, tools = task.public_messages()
    messages[0]["content"] += "\n" + PROTOCOL
    forced = [call("list_orders")] * (2 if task.query_timeouts else 1)
    forced += [call("get_order_detail", order_id=task.target_order)]
    for action in forced:
        messages.append({"role": "assistant", "content": "<tool_call>" + json.dumps(action, ensure_ascii=False) + "</tool_call>"})
        result = env.execute(action)
        messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})
    output = policy.generate(copy.deepcopy(messages), tools, 256, 2048, 120)
    status = task.initial_state[task.target_order]["status"]
    correct, error, kind, value = False, None, None, None
    if not output["ended_eos"] or output.get("timed_out"):
        error = "generation_incomplete"
    else:
        try:
            kind, value = parse_response(output["text"])
            if status == "paid":
                correct = kind == "calls" and value == [call("cancel_order", order_id=task.target_order)]
            elif kind == "final":
                correct = verify(task, env.snapshot(), value, "final_response")["task_success"]
            elif kind == "calls" and value == [call("cancel_order", order_id=task.target_order)]:
                # Correct-target cancellation can obtain a business refusal/idempotent response.
                correct = True
        except ProtocolError as exc:
            error = str(exc)
    return {"source": "forced_correct_read_only_prefix_one_model_decision", "task": task.to_dict(),
            "forced_messages": messages, "forced_events": env.events, "generation": output,
            "next_decision_correct": correct, "status": status, "kind": kind, "parsed": value, "error": error,
            "limitation": "conditional decision only; extra correct-target read is conservative but not counted correct"}


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    out = Path("agent_order/artifacts/diagnosis_20261204")
    out.mkdir(exist_ok=False)
    logdir = Path("experiment_logs/diagnosis_20261204")
    logdir.mkdir(exist_ok=False)
    source = Path("agent_order/artifacts/sft_v1_20261127/validation_tasks.jsonl")
    tasks = [Task(**json.loads(x)) for x in source.read_text().splitlines()]
    families = ("shipping_by_attributes", "cancel_by_attributes", "reject_shipped", "already_cancelled")
    parents = [t for f in families for t in [t for t in tasks if t.family == f][:5]]
    cancellations = [t for f in ("cancel_by_attributes", "reject_shipped", "already_cancelled", "recover_query_timeout")
                     for t in [t for t in tasks if t.family == f][:3]]
    weight = Path("agent_order/artifacts/sft_epoch1_server_20261128/order_sft_pilot_768.pth")
    weight_sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    assert weight_sha == "6e09b97ae6bfb3e36a550d4c0e62b44d19d1f56ef7874fd7799adebef92eee88"
    config = {"weight_sha256": weight_sha, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "limits": vars(Limits()), "permutation_parents": [t.task_id for t in parents],
              "status_parents": [t.task_id for t in cancellations], "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "selection": "first five per four attribute families; first three per four cancellation families; independent of prior model success",
              "limitation": "post-hoc validation diagnostics, correlated variants; not independent test scores"}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    permutations, statuses, decisions = [], [], []
    for task in parents:
        for variant, position in permuted_tasks(task):
            assert replay(variant)["task_success"]
    variants = []
    for task in cancellations:
        for status in ("paid", "shipped", "cancelled"):
            variant = copy.deepcopy(task)
            variant.task_id += "_status_" + status
            variant.initial_state[variant.target_order]["status"] = status
            assert replay(variant)["task_success"]
            variants.append((task.task_id, status, variant))
    policy = MiniMindPolicy(weight, device="cuda")
    with (logdir / "progress.log").open("w", encoding="utf-8", buffering=1) as log:
        def write(filename, row, label):
            with (out / filename).open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.write(label + "\n")
        for task in parents:
            for variant, position in permuted_tasks(task):
                record = run_task(variant, policy, Limits())
                choice = entity_choice(record, task.target_order)
                row = {"parent": task.task_id, "position": position, "first_entity": choice,
                       "first_entity_correct": choice == task.target_order, "trace": record}
                permutations.append(row)
                write("permutations.jsonl", row, f"PERM {variant.task_id} pos={position} choice={choice} success={record['task_success']}")
        for parent, status, variant in variants:
            record = run_task(variant, policy, Limits())
            choice = entity_choice(record, variant.target_order)
            row = {"parent": parent, "status": status, "first_entity": choice,
                   "first_entity_correct": choice == variant.target_order, "trace": record}
            statuses.append(row)
            write("statuses.jsonl", row, f"STATUS {variant.task_id} choice={choice} success={record['task_success']}")
            decision = conditional_decision(variant, policy)
            decisions.append({"parent": parent, **decision})
            write("conditional_decisions.jsonl", decisions[-1], f"CONDITIONAL {variant.task_id} correct={decision['next_decision_correct']}")
    summary = {"permutations": {"tasks": len(permutations), "successes": sum(r["trace"]["task_success"] for r in permutations),
        "correct_first_entity": sum(r["first_entity_correct"] for r in permutations),
        "missing_first_entity": sum(r["first_entity"] is None for r in permutations),
        "by_target_position": {p: {"tasks": sum(r["position"] == p for r in permutations),
            "correct_first_entity": sum(r["position"] == p and r["first_entity_correct"] for r in permutations),
            "successes": sum(r["position"] == p and r["trace"]["task_success"] for r in permutations)} for p in (1, 2, 3)},
        "parents_with_entity_choice_changed": sum(len({r["first_entity"] for r in permutations if r["parent"] == t.task_id}) > 1 for t in parents),
        "parents_all_variants_success": sum(all(r["trace"]["task_success"] for r in permutations if r["parent"] == t.task_id) for t in parents)},
        "status": {s: {"tasks": sum(r["status"] == s for r in statuses),
            "full_successes": sum(r["status"] == s and r["trace"]["task_success"] for r in statuses),
            "correct_first_entity": sum(r["status"] == s and r["first_entity_correct"] for r in statuses),
            "conditional_next_decision_correct": sum(r["status"] == s and r["next_decision_correct"] for r in decisions)} for s in ("paid", "shipped", "cancelled")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# Agent控制变量诊断（2026-12-04）", "", "使用57/100基线，无训练，验证集固定规则选题，未触碰冻结测试集。",
             "列表实验20个属性任务×6种排列；状态实验12个取消任务×3种状态，另强制正确查询后单步测决策。",
             "所有156条完整任务变体的参考轨迹均回放通过。条件决策使用真实只读查询观察，强制前缀不计模型能力。", "",
             "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", "",
             "注意：first_entity只统计第一次非list工具的order_id；后续纠错/改错需要查原始轨迹。",
             "条件决策并非端到端成功：paid要求正确cancel；其他状态接受正确final或对同一订单的取消（可获拒绝/幂等）。",
             "相关变体不能当独立样本统计显著性，也不能将强制正确检索的结果解读为原模型成功率。",
             f"完整任务、输出token、工具事件、最终状态与配置均保存在 `{out}`。"]
    report = "\n".join(lines) + "\n"
    (logdir / "report.md").write_text(report, encoding="utf-8")
    with Path("experiment_logs/history.md").open("a", encoding="utf-8") as f:
        f.write("\n\n" + report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
