"""Matched 10000 presentations: 1k x10 epochs vs 10k x1 epoch, both from W0."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .run_data_scale import metrics, read, sha


def exposure_audit(indices, n, presentations=10000):
    assert len(indices) == presentations
    assert set(indices) == set(range(n))
    histogram = Counter(indices)
    assert set(histogram.values()) == {presentations // n}
    for offset in range(0, presentations, n):
        assert len(set(indices[offset:offset+n])) == n
    return {"presentations": len(indices), "unique_examples": len(histogram),
            "min_repeats": min(histogram.values()), "max_repeats": max(histogram.values()),
            "complete_epochs": presentations // n}


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    folder = Path("agent_order/artifacts/data_scale_full_epoch_20261204")
    logs = Path("experiment_logs/data_scale_full_epoch_20261204")
    folder.mkdir(exist_ok=False)
    logs.mkdir(exist_ok=False)
    source = Path("agent_order/artifacts/data_scale_20261204")
    earlier = json.loads(Path("experiment_logs/data_scale_20261204/results.json").read_text())

    def progress(text):
        with (logs / "progress.log").open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + " " + text + "\n")

    def run(args, label):
        command = [sys.executable, "-u", "-m", *args]
        with (logs / "commands.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "command": command, "label": label,
                                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
        progress("START " + label)
        with (logs / f"{label}.log").open("w", encoding="utf-8") as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
        progress("DONE " + label)

    try:
        design = {"sizes": [1000, 10000], "updates": 2500, "batch_size": 4,
                  "sample_presentations": 10000, "learning_rate": 3e-6, "seed": 20261204,
                  "base_weight": "agent_order/artifacts/weights/full_sft_768.pth",
                  "base_sha256": "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0",
                  "validation200_sha256": sha(source / "validation200_tasks.jsonl"), "datasets": {},
                  "selection": "final 2500-step exports evaluated, no intermediate validation selection",
                  "limitation": "single seed, same synthetic templates; validation sets already used in prior scale study"}
        assert sha(design["base_weight"]) == design["base_sha256"]
        for n in design["sizes"]:
            manifest = json.loads((source / f"n{n}/manifest.json").read_text())
            assert sha(source / f"n{n}/train_sft.jsonl") == manifest["file_sha256"]["train_sft.jsonl"]
            design["datasets"][n] = manifest
        assert read(source / "n1000/train_sft.jsonl") == read(source / "n10000/train_sft.jsonl")[:1000]
        (logs / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
        results = []
        for n in design["sizes"]:
            path = folder / f"n{n}"
            path.mkdir()
            run(["agent_order.sft_pilot", "--weight", design["base_weight"],
                 "--expected-weight-sha256", design["base_sha256"],
                 "--data", str(source / f"n{n}/train_sft.jsonl"), "--manifest", str(source / f"n{n}/manifest.json"),
                 "--output-dir", str(path / "training"), "--steps", "2500", "--batch-size", "4",
                 "--learning-rate", "3e-6", "--seed", "20261204", "--max-seq-len", "1536",
                 "--checkpoint-steps", "1000", "1500", "2000", "--log-interval", "250"], f"n{n}_train")
            report = json.loads((path / "training/report.json").read_text())
            indices = json.loads((path / "training/sample_indices.json").read_text())
            audit = exposure_audit(indices, n)
            assert sha(path / "training/sample_indices.json") == report["sample_indices_sha256"]
            assert report["unique_samples_seen"] == n and report["processed_samples"] == 10000
            assert report["skipped_updates"] == 0 and report["strict_reload"]
            assert report["training_data_sha256"] == design["datasets"][n]["file_sha256"]["train_sft.jsonl"]
            (path / "exposure_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
            run(["agent_order.evaluate", "--weight", str(path / "training/order_sft_pilot_768.pth"),
                 "--tasks-file", str(source / "validation200_tasks.jsonl"), "--count", "200",
                 "--output-dir", str(path / "validation200"), "--device", "cuda"], f"n{n}_eval")
            run(["agent_order.analyze_badcases", "--run-dir", str(path / "validation200")], f"n{n}_badcases")
            records = read(path / "validation200/traces.jsonl")
            assert [r["task"] for r in records] == read(source / "validation200_tasks.jsonl")
            results.append({"n": n, "training": report, "exposure": audit,
                            "old_validation": metrics(records[:100]), "fresh_validation": metrics(records[100:])})
            (logs / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        lines = ["# 足量数据与训练预算对照（2026-12-04）", "", "两组从原始W0开始，batch4、LR3e-6，2500次更新/10000条样本呈现；复用上一轮嵌套训练池与两份固定验证集。",
                 "数据版本、W0、seed与预处理相同；新优化器从头训练，未从1000步的纯权重重启。", "",
                 "|数据池|更新数|实际不同样本数|等效轮数|旧验证/100|新验证/100|新验证首次定位/100|",
                 "|---:|---:|---:|---:|---:|---:|---:|"]
        for n in (1000, 10000):
            prev = next(r for r in earlier if r["n"] == n)
            curr = next(r for r in results if r["n"] == n)
            lines.append(f"|{n}|1000|{prev['expected_distinct_training_samples_seen']}|{4000/n:g}|{prev['old_validation']['successes']}|{prev['fresh_validation']['successes']}|{prev['fresh_validation']['first_entity_correct']}|")
            lines.append(f"|{n}|2500|{curr['exposure']['unique_examples']}|{curr['exposure']['complete_epochs']}|{curr['old_validation']['successes']}|{curr['fresh_validation']['successes']}|{curr['fresh_validation']['first_entity_correct']}|")
        lines += ["", "实际采样索引完整保存并验证：1k每条恰好呈现10次，10k每条恰好呈现1次，每轮无遗漏或重复。",
                  "预算按更新数、样本呈现和padding token匹配；监督token随数据内容变化。单seed，不证明统计显著性。",
                  "表中旧/新验证集都已参与此前研究，不是新的独立测试成绩。封存测试集未读取或评分。",
                  "只评测预先指定的最终2500步，保存1000/1500/2000步用于后续诊断，不按当前验证集挑最佳。",
                  "导出检查点不含优化器状态，不能当作精确续训快照。训练耗时包括中间检查点保存，不作显卡速度标准比较。",
                  f"配置、采样审计、日志、权重、200条轨迹与badcase：`{folder}`；汇总：`{logs}`。"]
        text = "\n".join(lines) + "\n"
        (logs / "report.md").write_text(text, encoding="utf-8")
        with Path("experiment_logs/history.md").open("a", encoding="utf-8") as f:
            f.write("\n\n" + text)
        progress("COMPLETE")
        print(text, flush=True)
    except BaseException as exc:
        (logs / "failure.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
