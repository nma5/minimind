"""Frozen-weight robustness: tool-observation whitespace and list permutations."""
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

from .diagnose_order_agent import entity_choice
from .environment import OrderEnvironment
from .evaluate import Limits, MiniMindPolicy, run_task
from .replay import replay
from .tasks import Task
from .verifier import verify


def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def formatted_observations(messages, style):
    if style not in ("spaced", "compact"):
        raise ValueError(style)
    result = copy.deepcopy(messages)
    for original, message in zip(messages, result):
        if message["role"] != "tool":
            continue
        value = json.loads(message["content"])
        message["content"] = json.dumps(value, ensure_ascii=False,
                                        separators=(",", ":") if style == "compact" else None)
        assert json.loads(message["content"]) == json.loads(original["content"])
        if style == "spaced":
            assert message["content"] == original["content"], "Control must match original evaluator exactly"
    return result


class ObservationPolicy:
    def __init__(self, policy, style):
        self.policy, self.style = policy, style

    def generate(self, messages, tools, *budgets):
        actual = formatted_observations(messages, self.style)
        output = self.policy.generate(actual, tools, *budgets)
        # Persist exactly what the model received; outer traces retain environment messages.
        output["policy_input_messages"] = actual
        output["observation_format"] = self.style
        return output


def trace_summary(records):
    return {"tasks": len(records), "successes": sum(r["task_success"] for r in records),
            "correct_first_entity": sum(entity_choice(r, r["task"]["target_order"]) == r["task"]["target_order"] for r in records),
            "termination_counts": dict(Counter(r["termination_reason"] for r in records)),
            "first_errors": dict(Counter(r["first_error"]["type"] for r in records if r["first_error"])),
            "executed_calls": sum(len(r["events"]) for r in records),
            "total_new_tokens": sum(r["new_tokens"] for r in records),
            "by_family": {f: {"tasks": sum(r["task"]["family"] == f for r in records),
                               "successes": sum(r["task"]["family"] == f and r["task_success"] for r in records)}
                          for f in sorted({r["task"]["family"] for r in records})}}


def verify_trace(record):
    task = Task(**record["task"])
    env = OrderEnvironment(task.initial_state, task.user_id, task.query_timeouts)
    for e in record["events"]:
        assert env.snapshot() == e["before"]
        assert env.execute(e["call"]) == e["result"]
        assert env.snapshot() == e["after"]
    assert env.snapshot() == record["final_state"]
    verdict = verify(task, record["final_state"], record["final_response"], record["termination_reason"])
    assert verdict["task_success"] == record["task_success"] and verdict["checks"] == record["checks"]


def paired_results(left, right):
    assert [r["task"] for r in left] == [r["task"] for r in right]
    return {"spaced_fail_compact_success": [b["task"]["task_id"] for a, b in zip(left, right) if not a["task_success"] and b["task_success"]],
            "spaced_success_compact_fail": [b["task"]["task_id"] for a, b in zip(left, right) if a["task_success"] and not b["task_success"]],
            "first_generation_token_differences": sum(a["generations"][0]["token_ids"] != b["generations"][0]["token_ids"] for a, b in zip(left, right)),
            "any_generation_token_differences": sum([g["token_ids"] for g in a["generations"]] != [g["token_ids"] for g in b["generations"]] for a, b in zip(left, right))}


def permutation_summary(records, metadata):
    grouped = {}
    for record, row in zip(records, metadata):
        assert record["task"] == row["trace"]["task"]
        grouped.setdefault(row["parent"], []).append(record)
    return {"parents": len(grouped),
            "all_permutations_success": sum(all(r["task_success"] for r in group) for group in grouped.values()),
            "entity_choice_changes": sum(len({entity_choice(r, r["task"]["target_order"]) for r in group}) > 1 for group in grouped.values()),
            "by_target_position": {p: trace_summary([r for r, m in zip(records, metadata) if m["position"] == p]) for p in (1, 2, 3)}}


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    artifact = Path("agent_order/artifacts/candidate_robustness_20261206")
    logs = Path("experiment_logs/candidate_robustness_20261206")
    gpu = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True)
    memory, utilization = map(int, gpu.stdout.strip().split(","))
    if memory > 1000 or utilization > 10:
        raise RuntimeError("GPU0 occupied; no evaluation started")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    artifact.mkdir(exist_ok=False)
    logs.mkdir(exist_ok=False)

    def progress(message):
        with (logs / "progress.log").open("a", encoding="utf-8") as f:
            f.write(datetime.now(timezone.utc).isoformat() + " " + message + "\n")

    try:
        candidate_path = Path("experiment_logs/seed_replication_20261205/candidate_checkpoint.json")
        candidate = json.loads(candidate_path.read_text())
        weight = Path(candidate["weight"])
        expected_sha = "d2c34d05956a8f18be6841983bd421aee6e2989a77491cb6ea639434c94f2b8c"
        assert candidate["sha256"] == sha(weight) == expected_sha
        validation_file = Path("agent_order/artifacts/data_scale_20261204/validation200_tasks.jsonl")
        validation = [Task(**r) for r in read(validation_file)]
        previous = read("agent_order/artifacts/seed_replication_20261205/n10000/validation200/traces.jsonl")
        assert [t.to_dict() for t in validation] == [r["task"] for r in previous]
        permutation_file = Path("agent_order/artifacts/diagnosis_20261204/permutations.jsonl")
        metadata = read(permutation_file)
        permutations = [Task(**r["trace"]["task"]) for r in metadata]
        assert len(validation) == 200 and len(permutations) == 120
        for task in validation + permutations:
            assert replay(task)["task_success"]
        policy = MiniMindPolicy(weight, "cuda")
        policy.torch.manual_seed(42)
        config = {"date": "2026-12-06", "weight_sha256": expected_sha, "model": policy.metadata,
                  "validation_task_sha256": sha(validation_file), "permutation_source_sha256": sha(permutation_file),
                  "limits": vars(Limits()), "conditions": ["spaced", "compact"], "no_training": True,
                  "input_change": "only JSON whitespace in role=tool observations; same keys/order/values and array order",
                  "control": "spaced observations exactly match default evaluator", "frozen_test_used": False,
                  "limitation": "post-hoc synthetic development robustness; 120 variants from 20 correlated parents"}
        (artifact / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        all_records, summaries = {}, {}
        for label, tasks in (("validation200", validation), ("permutation120", permutations)):
            for style in ("spaced", "compact"):
                name = f"{label}_{style}"
                records = []
                progress("START " + name)
                with (artifact / f"{name}_traces.jsonl").open("w", encoding="utf-8") as f:
                    for index, task in enumerate(tasks):
                        r = run_task(task, ObservationPolicy(policy, style), Limits())
                        verify_trace(r)
                        records.append(r)
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f.flush()
                        progress(f"{name} {index+1}/{len(tasks)} {task.task_id} success={r['task_success']} stop={r['termination_reason']}")
                all_records[name] = records
                summary = trace_summary(records)
                if label == "validation200":
                    summary["old_validation"] = trace_summary(records[:100])
                    summary["fresh_validation"] = trace_summary(records[100:])
                else:
                    summary["permutation_robustness"] = permutation_summary(records, metadata)
                summaries[name] = summary
                (artifact / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                progress("DONE " + name)
        pairs = {label: paired_results(all_records[f"{label}_spaced"], all_records[f"{label}_compact"])
                 for label in ("validation200", "permutation120")}
        # Before a tool observation is returned, both conditions must be identical.
        assert all(r["first_generation_token_differences"] == 0 for r in pairs.values())
        replay_check = paired_results(previous, all_records["validation200_spaced"])
        summary = {"conditions": summaries, "paired_format_changes": pairs,
                   "spaced_vs_previous_run": replay_check, "all_trace_rescoring_and_tool_replay_verified": True}
        (logs / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        lines = ["# 候选权重稳健性诊断（2026-12-06）", "", "固定第二种子10k权重，无训练、不改提示词、协议、工具语义或解码预算。",
                 "对200条开发验证题与120条列表排列变体分别测试原带空格工具JSON和紧凑工具JSON，共640次完整交互。", "",
                 "|工具观察格式|旧验证/100|新验证/100|排列诊断/120|首次定位/120|全部排列正确母题/20|选择随排列变化母题/20|",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for style in ("spaced", "compact"):
            v = summaries[f"validation200_{style}"]
            p = summaries[f"permutation120_{style}"]
            rb = p["permutation_robustness"]
            lines.append(f"|{style}|{v['old_validation']['successes']}|{v['fresh_validation']['successes']}|{p['successes']}|{p['correct_first_entity']}|{rb['all_permutations_success']}|{rb['entity_choice_changes']}|")
        lines += ["", "配对格式变化：", "```json", json.dumps(pairs, indent=2), "```", "",
                  "原格式重复评测与上一轮输出差异：", "```json", json.dumps(replay_check, indent=2), "```", "",
                  "所有320个任务/变体先经参考轨迹回放；640份模型轨迹均重新验分、重放工具，输入工具观察仅改空格且语义保持一致。",
                  "模型实际接收的每轮messages完整写入generations.policy_input_messages，便于审计不同格式的输入。",
                  "未使用封存测试集；两份验证集已参与开发，顺序变体相关，不能作为独立测试或真实业务成绩。",
                  "若紧凑格式更好也只是改变了推理条件，不能冒充模型训练提升；默认评测实现保持不变。",
                  f"配置和全部轨迹：`{artifact}`；可读进度和结果：`{logs}`。"]
        report = "\n".join(lines) + "\n"
        (logs / "report.md").write_text(report, encoding="utf-8")
        with Path("experiment_logs/history.md").open("a", encoding="utf-8") as f:
            f.write("\n\n" + report)
        progress("COMPLETE")
        print(report, flush=True)
    except BaseException as exc:
        (logs / "failure.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        progress("FAILED")
        raise


if __name__ == "__main__":
    main()
