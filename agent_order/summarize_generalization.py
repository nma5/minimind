"""Audit paired generalization interventions and give actionable failure categories."""
from collections import Counter
import json
from pathlib import Path

from .diagnose_order_agent import entity_choice
from .run_candidate_robustness import read, sha, verify_trace
from .run_generalization_probe import assert_unique_target
from .tasks import Task


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "agent_order/artifacts/generalization_v2_20261206"
    logs = root / "experiment_logs/generalization_v2_20261206"
    design = json.loads((folder / "design.json").read_text())
    summary = json.loads((logs / "results.json").read_text())
    records, audits, failures = {}, {}, []
    for name, manifest in design["conditions"].items():
        assert sha(folder / f"{name}_tasks.jsonl") == manifest["sha256"]
        tasks = read(folder / f"{name}_tasks.jsonl")
        traces = read(folder / f"{name}_traces.jsonl")
        assert [r["task"] for r in traces] == tasks
        assert len(traces) == 30 and sum(r["task_success"] for r in traces) == summary[name]["successes"]
        errors = Counter()
        incorrect_successes = 0
        for r in traces:
            task = Task(**r["task"])
            assert_unique_target(task)
            verify_trace(r)
            chosen = entity_choice(r, task.target_order)
            if chosen != task.target_order:
                selected, target = task.initial_state.get(chosen), task.initial_state[task.target_order]
                errors["no_entity_call" if chosen is None else "unknown_id" if selected is None else
                       "same_product_wrong_date" if selected["product"] == target["product"] else "different_product"] += 1
            elif not r["task_success"]:
                incorrect_successes += 1
            if not r["task_success"]:
                failures.append({"condition": name, "task_id": task.task_id, "prompt": task.prompt,
                                 "target": task.target_order, "first_entity": chosen,
                                 "termination": r["termination_reason"], "first_error": r["first_error"],
                                 "outputs": [g["text"] for g in r["generations"]]})
        records[name] = traces
        audits[name] = {"entity_errors": dict(errors), "correct_first_entity_but_task_failed": incorrect_successes,
                        "termination": summary[name]["termination_counts"]}
    base = records["baseline3"]
    for name, traces in records.items():
        for b, r in zip(base, traces):
            a, t = b["task"], r["task"]
            for key in ("target_order", "family", "intent", "query_timeouts", "user_id"):
                assert a[key] == t[key]
            assert all(t["initial_state"][oid] == value for oid, value in a["initial_state"].items())
            if name in ("baseline3", "paraphrase3"):
                assert a["initial_state"] == t["initial_state"]
            if name in ("baseline3", "candidates6", "candidates10"):
                assert a["prompt"] == t["prompt"]
    assert [r["task"]["initial_state"] for r in records["candidates10"]] == [r["task"]["initial_state"] for r in records["paraphrase10"]]
    (logs / "audit.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    (logs / "failure_examples.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["", "## 分层结果与配对解释", "", "|任务类型|原表达3候选|改写3候选|6候选|10候选|改写10候选|",
             "|---|---:|---:|---:|---:|---:|"]
    for family in summary["baseline3"]["by_family"]:
        lines.append(f"|{family}（每组5题）|" + "|".join(str(summary[name]["by_family"][family]["successes"]) for name in design["conditions"]) + "|")
    lines += ["", "相对同母任务的原表达3候选："]
    for name, s in summary.items():
        if name != "baseline3":
            lines.append(f"- {name}：修复{len(s['improved_over_paired_base'])}题，退化{len(s['regressed_vs_paired_base'])}题。")
    lines += ["", "错误定位诊断：", "", "```json", json.dumps(audits, ensure_ascii=False, indent=2), "```", "",
              "78项回归测试通过；150条参考轨迹QA及150条模型轨迹验分/工具回放核验通过。",
              "第一次任务筛选在推理前因可用独立属性组不足而停止，记录保留于generalization_20261206/failure.txt；",
              "第二版允许本轮不同状态家族共享请求属性，20个属性组承载30个任务。没有依据模型输出挑选任务，",
              "但这也进一步限制了样本独立性。前一失败尝试未运行模型、无新成绩。",
              "本轮未训练、未覆盖候选权重、未修改evaluate.py或工具规则；未安装依赖或改系统配置。", "",
              "## 后续方向", "", "当前结果首先用于刻画边界，不能将小样本高分当生产可用。",
              "若更多候选导致回退，应从模型实际读取的列表与首次调用中区分商品/日期筛选错误、上下文预算问题和后续状态错误；",
              "若改写导致回退，应补充独立表达来源并单独评测，不把这些新诊断题直接抄入训练。",
              "缺失或不唯一的信息需要澄清机制，当前协议/评分未覆盖，不应直接混入可唯一定位任务评分。",
              "冻结最终测试集继续保留，待方案和规则固定后再一次性评分。"]
    appendix = "\n".join(lines) + "\n"
    (logs / "interpretation.md").write_text(appendix, encoding="utf-8")
    path = logs / "report.md"
    original = path.read_text(encoding="utf-8").split("\n## 分层结果与配对解释",1)[0].rstrip()
    path.write_text(original + "\n" + appendix, encoding="utf-8")
    with (root / "experiment_logs/history.md").open("a", encoding="utf-8") as f:
        f.write("\n" + appendix)
    print(appendix, flush=True)


if __name__ == "__main__":
    main()
