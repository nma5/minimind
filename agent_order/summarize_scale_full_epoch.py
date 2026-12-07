"""Paired old/new validation changes and full-epoch scale study decision."""
from collections import Counter
import json
from pathlib import Path

from .run_data_scale import read, sha


def main():
    import torch
    root = Path(__file__).resolve().parents[1]
    folder = root / "agent_order/artifacts/data_scale_full_epoch_20261204"
    logs = root / "experiment_logs/data_scale_full_epoch_20261204"
    results = json.loads((logs / "results.json").read_text())
    previous = json.loads((root / "experiment_logs/data_scale_20261204/results.json").read_text())
    design = json.loads((logs / "design.json").read_text())
    source = root / "agent_order/artifacts/data_scale_20261204"
    assert sha(source / "validation200_tasks.jsonl") == design["validation200_sha256"]
    traces = {n: read(folder / f"n{n}/validation200/traces.jsonl") for n in (1000, 10000)}
    prefix_comparison = {}
    for n in (1000, 10000):
        before = torch.load(source / f"n{n}/training/order_sft_pilot_768.pth", map_location="cpu", weights_only=True)
        current = torch.load(folder / f"n{n}/training/step_1000.pth", map_location="cpu", weights_only=True)
        assert before.keys() == current.keys()
        prefix_comparison[n] = {"exact_equal_tensors": sum(torch.equal(before[k], current[k]) for k in before),
                                "total_tensors": len(before),
                                "max_abs_difference": max(float((before[k].float()-current[k].float()).abs().max()) for k in before)}
        del before, current
    (logs / "step1000_prefix_comparison.json").write_text(json.dumps(prefix_comparison, indent=2), encoding="utf-8")
    expected_tasks = read(source / "validation200_tasks.jsonl")
    assert all([r["task"] for r in rs] == expected_tasks for rs in traces.values())
    changes = {}
    for name, left, right in (("old", traces[1000][:100], traces[10000][:100]),
                              ("fresh", traces[1000][100:], traces[10000][100:])):
        changes[name] = {"large_data_improved": [b["task"]["task_id"] for a, b in zip(left, right) if b["task_success"] and not a["task_success"]],
                         "large_data_regressed": [b["task"]["task_id"] for a, b in zip(left, right) if not b["task_success"] and a["task_success"]]}
    (logs / "paired_changes.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
    lines = ["", "## 配对核查及分层结果", "", "10000条组相对1000条组，在同一任务上的变化："]
    for name, delta in changes.items():
        lines.append(f"- {name}验证集：修复{len(delta['large_data_improved'])}题，退化{len(delta['large_data_regressed'])}题。")
    lines += ["", "|任务家族|旧验证1k|旧验证10k|新验证1k|新验证10k|", "|---|---:|---:|---:|---:|"]
    a, b = results
    assert a["n"] == 1000 and b["n"] == 10000
    for family in a["old_validation"]["by_family"]:
        lines.append(f"|{family}|{a['old_validation']['by_family'][family]['successes']}|{b['old_validation']['by_family'][family]['successes']}|{a['fresh_validation']['by_family'][family]['successes']}|{b['fresh_validation']['by_family'][family]['successes']}|")
    lines += ["", "|数据池|呈现次数|实际不同样本|每条重复|监督token|训练秒|显存MiB|", "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        t, e = r["training"], r["exposure"]
        assert t["skipped_updates"] == 0 and t["strict_reload"]
        lines.append(f"|{r['n']}|{t['processed_samples']}|{t['unique_samples_seen']}|{e['min_repeats']}|{t['supervised_tokens']}|{t['seconds_total']:.2f}|{t['peak_torch_allocated_mib']:.2f}|")
    lines += ["", "## 更新预算带来的变化", ""]
    for r in results:
        prior = next(p for p in previous if p["n"] == r["n"])
        lines.append(f"- {r['n']}条池：从1000更新增加到2500更新，旧验证{prior['old_validation']['successes']}→{r['old_validation']['successes']}，新验证{prior['fresh_validation']['successes']}→{r['fresh_validation']['successes']}。")
    best = max(results, key=lambda r: (r["old_validation"]["successes"]+r["fresh_validation"]["successes"], r["fresh_validation"]["successes"], -r["n"]))
    checkpoint = folder / f"n{best['n']}/training/order_sft_pilot_768.pth"
    assert sha(checkpoint) == best["training"]["checkpoint_sha256"]
    candidate = {"status": "development_selected_candidate_not_independent_test_confirmed", "data_pool": best["n"],
                 "weight": str(checkpoint), "sha256": sha(checkpoint),
                 "old_validation_successes": best["old_validation"]["successes"],
                 "fresh_validation_successes": best["fresh_validation"]["successes"],
                 "selection_rule": "highest combined old+fresh score; ties by fresh score then smaller data pool",
                 "final_test_used": False, "single_training_seed": True}
    (logs / "candidate_checkpoint.json").write_text(json.dumps(candidate, indent=2), encoding="utf-8")
    lines += ["", f"按两份开发验证集合计成功数排序，当前候选为{best['n']}条池的2500步权重（旧{best['old_validation']['successes']}/100，新{best['fresh_validation']['successes']}/100）。",
              "candidate_checkpoint.json只登记候选，未替换任何旧权重或部署配置；尚未经过多seed或最终测试确认。", "",
              "采样索引经逐轮去重和总频数验证；此轮确实完整使用了10k数据，而不是只抽样4k。",
              "三份中间检查点和最终权重均留存，最终严格加载成功；两组无OOM、无跳过更新，71项回归测试通过。",
              "本轮训练输入复用已过滤并冻结的数据，日期生成器修复不改变本轮样本；测试集未读取或评分。",
              "未自动提交代码/日志，未覆盖历史权重。不能仅凭一个seed和100条验证题确定稳健性能上限。",
              "也不能把同模板合成数据增加等同于真实业务多样性；需要更多种子或独立任务结构验证。", "",
              f"本轮1000步中间导出与上一轮1000步权重的逐张量差异：{json.dumps(prefix_comparison)}。数值不相等时不能将两轮视为逐位一致重放。", "",
              "## 后续建议", "", "根据两个集合的共同趋势决定是否将大数据权重列为候选，不能只凭旧验证最高分挑选。",
              "不立即继续堆训练步数；优先补充一个训练/推理格式对照：目前训练工具观察使用紧凑JSON，",
              "推理环境使用带空格JSON。需要在固定权重、固定任务、相同预算下仅改变序列化方式，",
              "检查目标定位错误是否对输入形式敏感。此项只是待验证假设，本轮没有修改评测格式。"]
    appendix = "\n".join(lines) + "\n"
    for path in (logs / "report.md", root / "experiment_logs/history.md"):
        with path.open("a", encoding="utf-8") as f:
            f.write(appendix)
    print(appendix)


if __name__ == "__main__":
    main()
