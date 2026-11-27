"""Bounded reference runner for environment QA; no model capability measured."""
import argparse
import copy
import json
from pathlib import Path

from .environment import OrderEnvironment, ENV_VERSION
from .tasks import generate_tasks, reference_plan
from .verifier import verify


def reference_response(task, events):
    """Format observed tool results; never fill query answers from the goal."""
    if not events:
        return {"order_id": task.target_order, "outcome": "no_observation", "data": {}}
    result = events[-1]["result"]
    if not result.get("ok"):
        return {"order_id": result.get("order_id", task.target_order),
                "outcome": result.get("error", "tool_error"), "data": {}}
    oid = result.get("order_id", task.target_order)
    if task.intent == "detail":
        return {"order_id": oid, "outcome": "detail", "data": {
            k: result[k] for k in ("product", "created_at", "status") if k in result}}
    if task.intent == "shipping":
        return {"order_id": oid, "outcome": "shipping", "data": {
            k: result[k] for k in ("shipping_status",) if k in result}}
    outcome = {"shipped": "not_cancellable", "cancelled": "cancelled",
               "already_cancelled": "already_cancelled"}.get(result.get("status"), "not_completed")
    # A detail read of an already cancelled order is an idempotent report.
    if events[-1]["call"]["name"] == "get_order_detail" and result.get("status") == "cancelled":
        outcome = "already_cancelled"
    return {"order_id": oid, "outcome": outcome, "data": {}}


def replay(task, plan=None, final_response=None, max_calls=4):
    if type(max_calls) is not int or max_calls < 0:
        raise ValueError("max_calls must be a nonnegative integer")
    env = OrderEnvironment(task.initial_state, user_id=task.user_id, query_timeouts=task.query_timeouts)
    plan = reference_plan(task) if plan is None else plan
    termination = "final_response"
    for index, item in enumerate(plan):
        if index >= max_calls:
            termination = "max_calls"
            break
        env.execute(item)
    # Oracle planning is for QA; the answer is based on actual tool observations.
    response = reference_response(task, env.events) if final_response is None else final_response
    result = verify(task, env.snapshot(), response, termination)
    return {"source": "oracle_reference_replay_not_model_evaluation", "task": task.to_dict(),
            "events": copy.deepcopy(env.events), "final_state": env.snapshot(),
            "final_response": response, "termination_reason": termination, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "artifacts" / "dev_replay")
    args = parser.parse_args()
    tasks = generate_tasks(args.count, args.seed)
    records = [replay(task) for task in tasks]
    summary = {"source": "oracle_reference_replay_not_model_evaluation", "environment_version": ENV_VERSION,
               "seed": args.seed, "tasks": len(records), "passed": sum(r["task_success"] for r in records),
               "families": {family: sum(t.family == family for t in tasks) for family in sorted({t.family for t in tasks})}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in (("tasks.jsonl", [t.to_dict() for t in tasks]), ("traces.jsonl", records)):
        (args.output_dir / name).write_text("\n".join(json.dumps(v, ensure_ascii=False) for v in values) + "\n", encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Artifacts: {args.output_dir}")
    if summary["passed"] != summary["tasks"]:
        raise SystemExit("Reference replay failed")


if __name__ == "__main__":
    main()

