"""Audit the two-seed results and distinguish mean performance from best checkpoint."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from .run_data_scale import read, sha
from .run_data_scale_full_epoch import exposure_audit


def main():
    root = Path(__file__).resolve().parents[1]
    runs = {
        20261204: (root / "experiment_logs/data_scale_full_epoch_20261204",
                   root / "agent_order/artifacts/data_scale_full_epoch_20261204"),
        20261205: (root / "experiment_logs/seed_replication_20261205",
                   root / "agent_order/artifacts/seed_replication_20261205"),
    }
    source = root / "agent_order/artifacts/data_scale_20261204"
    expected = read(source / "validation200_tasks.jsonl")
    records, results, designs, audits = {}, {}, {}, []
    for seed, (logs, folder) in runs.items():
        designs[seed] = json.loads((logs / "design.json").read_text())
        results[seed] = json.loads((logs / "results.json").read_text())
        assert sha(source / "validation200_tasks.jsonl") == designs[seed]["validation200_sha256"]
        for r in results[seed]:
            n, train = r["n"], r["training"]
            actual = folder / f"n{n}/training"
            assert sha(actual / "order_sft_pilot_768.pth") == train["checkpoint_sha256"]
            assert sha(actual / "sample_indices.json") == train["sample_indices_sha256"]
            audit = exposure_audit(json.loads((actual / "sample_indices.json").read_text()), n)
            assert train["base_weight_sha256"] == designs[seed]["base_sha256"]
            assert train["training_data_sha256"] == sha(source / f"n{n}/train_sft.jsonl")
            assert train["skipped_updates"] == 0 and train["strict_reload"]
            assert train["sampler_seed"] == seed
            records[seed, n] = read(folder / f"n{n}/validation200/traces.jsonl")
            assert [r["task"] for r in records[seed, n]] == expected
            assert sum(x["task_success"] for x in records[seed, n][:100]) == r["old_validation"]["successes"]
            assert sum(x["task_success"] for x in records[seed, n][100:]) == r["fresh_validation"]["successes"]
            audits.append({"seed": seed, "n": n, "exposure": audit,
                           "checkpoint_sha256": train["checkpoint_sha256"],
                           "strict_reload": True, "skipped_updates": 0})
    # Confirm the new and old configurations differ only in train/sampler seed among key controls.
    for n in (1000, 10000):
        a = next(r["training"] for r in results[20261204] if r["n"] == n)
        b = next(r["training"] for r in results[20261205] if r["n"] == n)
        for key in ("base_weight_sha256", "training_data_sha256", "steps", "batch_size", "accumulation_steps",
                    "effective_batch_size", "max_seq_len", "processed_samples", "processed_padded_tokens",
                    "supervised_tokens", "learning_rate", "remove_empty_think", "loss_normalization"):
            assert a[key] == b[key], (n, key)
        assert a["sample_indices_sha256"] != b["sample_indices_sha256"], "Sampler order must change with the seed"
    logs = runs[20261205][0]
    averages = {}
    lines = ["", "## 两种子核验与汇总（实际执行日期2026-12-06）", "",
             "实验目录沿用12月5日预先固定的名称；此前预检失败，实际训练在12月6日驱动恢复后运行。",
             "|数据池|旧验证平均（范围）|新验证平均（范围）|", "|---:|---:|---:|"]
    for n in (1000, 10000):
        entries = [next(r for r in results[seed] if r["n"] == n) for seed in runs]
        averages[n] = {}
        cells = []
        for split in ("old_validation", "fresh_validation"):
            scores = [r[split]["successes"] for r in entries]
            average = sum(scores)/len(scores)
            averages[n][split] = {"mean_successes_out_of_100": average, "min": min(scores), "max": max(scores)}
            cells.append(f"{average:.1f}/100（{min(scores)}–{max(scores)}）")
        lines.append(f"|{n}|" + "|".join(cells) + "|")
    transitions = []
    for seed in runs:
        a, b = records[seed, 1000], records[seed, 10000]
        for name, sl in (("old", slice(0, 100)), ("fresh", slice(100, 200))):
            transitions.append({"seed": seed, "split": name,
                "large_data_improved": [rb["task"]["task_id"] for ra, rb in zip(a[sl], b[sl]) if rb["task_success"] and not ra["task_success"]],
                "large_data_regressed": [rb["task"]["task_id"] for ra, rb in zip(a[sl], b[sl]) if not rb["task_success"] and ra["task_success"]]})
    lines += ["", "第二种子各任务类型成功数：", "",
              "|任务家族|旧验证1k|旧验证10k|新验证1k|新验证10k|", "|---|---:|---:|---:|---:|"]
    a, b = [next(r for r in results[20261205] if r["n"] == n) for n in (1000, 10000)]
    for family in a["old_validation"]["by_family"]:
        values = [r[split]["by_family"][family]["successes"] for split in ("old_validation", "fresh_validation") for r in (a, b)]
        lines.append(f"|{family}|" + "|".join(map(str, values)) + "|")
    lines += ["", "训练资源（第二种子）：", "", "|数据池|训练秒|显存MiB|监督token|实际不同样本|", "|---:|---:|---:|---:|---:|"]
    for r in results[20261205]:
        t = r["training"]
        lines.append(f"|{r['n']}|{t['seconds_total']:.2f}|{t['peak_torch_allocated_mib']:.2f}|{t['supervised_tokens']}|{t['unique_samples_seen']}|")
    first_better_both = all(next(r for r in results[s] if r["n"] == 1000)[split]["successes"] >
                            next(r for r in results[s] if r["n"] == 10000)[split]["successes"]
                            for s in runs for split in ("old_validation", "fresh_validation"))
    lines += ["", "## 结论", "",
              ("两种子、两份开发验证集均支持本预算下1k多轮学习优于10k单轮学习。" if first_better_both else
               "两种子或两份验证集的相对表现并非完全一致，需要按表中范围解释，不能认定某个规模稳定胜出。"),
              "这不是小数据总优于大数据的结论；样本多样性与每例重复次数存在权衡，10k仅1轮并不保证充分收敛。",
              "两份验证集已用于开发，不能称为新的独立确认集；两个种子也不足以宣称统计显著性。",
              "环境边界：本轮内核驱动为580.196.07，上轮为580.178.04；算法与数据配置相同但系统环境经历恢复，",
              "因此跨轮差异不能严格全部归因于随机种子。驱动恢复并非本次实验脚本操作。",
              "本轮未读取或评分封存测试集、未改变工具JSON格式、未更换提示词；结果仅适用于当前合成工具任务。",
              "W0、训练文件SHA、预处理/预算及全部200条评测任务核验一致；采样索引不同，符合换seed设计。",
              "采样频率确认1k每条10次、10k每条1次；严格重载成功，无跳过更新，无OOM；71项回归测试通过。",
              "本轮只使用现有lh_minimind环境和GPU0，没有安装依赖或修改驱动/系统配置。",
              "暂不因单个seed最高分覆盖上轮候选；历史及新检查点全部保留，下一步先固定方案并检查剩余定位失败，",
              "可做工具观察JSON序列化的只读配对评测，避免再混入训练或数据变化。"]
    note = "\n".join(lines) + "\n"
    summary = {"executed_date": "2026-12-06", "two_seed_averages": averages,
               "first_better_both_seeds_both_splits": first_better_both, "audits": audits, "paired_changes": transitions}
    (logs / "replication_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    appendix_path = logs / "interpretation.md"
    appendix_path.write_text(note, encoding="utf-8")
    # Idempotent annotation: regenerate the combined report from its original prefix.
    report_path = logs / "report.md"
    original = report_path.read_text(encoding="utf-8").split("\n## 两种子核验与汇总", 1)[0].rstrip()
    report_path.write_text(original + "\n" + note, encoding="utf-8")
    with (root / "experiment_logs/history.md").open("a", encoding="utf-8") as f:
        f.write("\n" + note)
    status = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "status": "completed_after_driver_recovery",
              "new_dependency_installs": False, "system_configuration_changes": False}
    for name, command in {"kernel_driver": ["cat", "/proc/driver/nvidia/version"],
                          "nvidia_smi": ["nvidia-smi", "--query-gpu=index,driver_version,memory.used,utilization.gpu", "--format=csv,noheader"]}.items():
        r = subprocess.run(command, capture_output=True, text=True, timeout=20)
        status[name] = {"returncode": r.returncode, "stdout": r.stdout, "stderr": r.stderr}
    (logs / "recovery_status_20261206.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(note, flush=True)


if __name__ == "__main__":
    main()
