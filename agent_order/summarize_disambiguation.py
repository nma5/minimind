"""Verify reused control and annotate the grouped disambiguation experiment."""
import json
from pathlib import Path
import random
from collections import Counter

from .build_sft import fingerprint
from .run_disambiguation_experiment import rows


def main():
    root = Path(__file__).resolve().parents[1]
    artifact = root / "agent_order/artifacts/disambiguation_20261204"
    logs = root / "experiment_logs/disambiguation_20261204"
    results = json.loads((logs / "results.json").read_text())
    control = root / "agent_order/artifacts/mixture_t0_20261204"
    original = rows(root / "agent_order/artifacts/sft_v1_20261127/train_sft.jsonl")
    control_rows = rows(control / "train_sft.jsonl")
    manifest = json.loads((control / "manifest.json").read_text())
    assert all(source == "original" and fingerprint(r) == fingerprint(original[index])
               for r, (source, index) in zip(control_rows, manifest["selection"]))
    shuffled = list(range(1200))
    random.Random(20261206).shuffle(shuffled)
    inverse = {i: control_rows[position] for position, i in enumerate(shuffled)}
    expected = [inverse[i] for i in range(600)] + rows(artifact / "grouped_sft.jsonl")
    random.Random(20261206).shuffle(expected)
    assert expected == rows(artifact / "train_sft.jsonl")
    control_train, grouped_train = results[1]["train"], results[2]["train"]
    for key in ("base_weight_sha256", "learning_rate", "sampler_seed", "steps", "batch_size",
                "effective_batch_size", "max_seq_len", "processed_samples", "fixed_order", "remove_empty_think"):
        assert control_train[key] == grouped_train[key], key
    assert grouped_train["skipped_updates"] == 0
    base_rows = {r["task"]["task_id"]: r for r in rows(root / "agent_order/artifacts/sft_epoch1_server_validation100_20261128/traces.jsonl")}
    new_rows = rows(artifact / "validation100/traces.jsonl")
    assert all(r["task"] == base_rows[r["task"]["task_id"]]["task"] for r in new_rows)
    improved = [r["task"]["task_id"] for r in new_rows if r["task_success"] and not base_rows[r["task"]["task_id"]]["task_success"]]
    regressed = [r["task"]["task_id"] for r in new_rows if not r["task_success"] and base_rows[r["task"]["task_id"]]["task_success"]]
    checks = {"control_content_verified": True, "shared_replay_600_samples_verified": True,
              "config_matched": True, "paired_validation_tasks_verified": True,
              "improved_vs_base": improved, "regressed_vs_base": regressed}
    (logs / "control_audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    b, c, g = results
    lines = ["", "## 结论与核验", "",
             f"成组分支原验证集{g['validation_successes']}/100，原数据续训对照{c['validation_successes']}/100，起点{b['validation_successes']}/100。",
             f"排列诊断分别为成组{g['permutation_successes']}/120、原数据续训{c['permutation_successes']}/120、起点{b['permutation_successes']}/120。",
             f"相对起点修复{len(improved)}道原验证题，同时退化{len(regressed)}道。",
             "不以开发诊断指标单独选模型；原100题未超过57/100，因此本轮不晋级，保留原基线。", "",
             "对照复用核查通过：原数据文件逐条匹配原清单，共享600条回放内容及排列一致，初始化/学习率/seed/步数/batch/长度等配置一致。",
             "600条成组样本来自50个场景（25物流、25取消），每场景两种目标日期与全部六种排列；每位置200条。",
             "所有600条轨迹真实执行并通过验证，最大长度1256，无截断，监督标签完整；与原训练/留出集属性组不重叠。",
             f"监督token：对照{control_train['supervised_tokens']}，成组{grouped_train['supervised_tokens']}；匹配的是样本/更新预算，非token预算。",
             f"新分支训练{grouped_train['seconds_total']:.2f}秒，显存{grouped_train['peak_torch_allocated_mib']:.2f}MiB，未OOM、未跳过更新，严格重载通过。",
             "62项回归测试通过，冻结测试集未评分；代码/日志尚未提交。", "",
             "该实验同时改变了数据成组方式、任务配比与独立场景数量；不能把任何变化单独归因于顺序增强。",
             "下一轮需要限制变量：比较同一批基础场景的独立采样与成组排列，增加定位token/日期字段的专项诊断；",
             "只有验证定位能力与全任务同时改善后再晋级。"]
    appendix = "\n".join(lines) + "\n"
    for path in (logs / "report.md", root / "experiment_logs/history.md"):
        with path.open("a", encoding="utf-8") as f:
            f.write(appendix)
    print(appendix)


if __name__ == "__main__":
    main()
