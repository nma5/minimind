"""Trace continuation checkpoints with teacher-forced ID loss and live task evaluation."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from unittest.mock import patch

from .diagnose_order_agent import entity_choice
from .evaluate import MiniMindPolicy, Limits, run_task
from .tasks import Task, FAMILIES


def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]


def id_positions(prompt, offsets):
    spans = [(m.start(1), m.end(1)) for m in re.finditer(r'"order_id"\s*:\s*"([^"]+)"', prompt)]
    return [any(a < right and b > left for left, right in spans) for a, b in offsets]


def loss_probe(policy, samples):
    import datasets
    import torch
    from torch.nn import functional as F
    import dataset.lm_dataset as lm
    with patch.object(lm, "load_dataset", side_effect=lambda *a, **kw: datasets.Dataset.from_list(samples, features=kw["features"])):
        ds = lm.SFTDataset("audit.jsonl", policy.tokenizer, max_length=1536, remove_empty_think=False)
    totals = {"order_id": [0., 0, 0], "other": [0., 0, 0]}
    with torch.inference_mode():
        for sample in samples:
            prompt = ds.create_chat_prompt(sample["conversations"])
            encoded = policy.tokenizer(prompt, return_offsets_mapping=True)
            ids = encoded.input_ids
            assert len(ids) <= 1536
            labels = torch.tensor(ds.generate_labels(ids), device="cuda")[1:]
            masks = torch.tensor(id_positions(prompt, encoded.offset_mapping), device="cuda")[1:]
            out = policy.model(torch.tensor([ids], device="cuda"), use_cache=False)
            logits = out.logits[0, :-1].float()
            losses = F.cross_entropy(logits, labels, reduction="none", ignore_index=-100)
            correct = logits.argmax(-1) == labels
            for name, mask in (("order_id", masks), ("other", ~masks)):
                valid = mask & (labels != -100)
                totals[name][0] += float(losses[valid].sum())
                totals[name][1] += int(valid.sum())
                totals[name][2] += int(correct[valid].sum())
            del out, logits, losses, ids, labels
    return {name: {"token_count": n, "nll": total/n, "token_accuracy": correct/n}
            for name, (total, n, correct) in totals.items()}


def main():
    import torch
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    artifact = Path("agent_order/artifacts/learning_curve_20261204")
    logs = Path("experiment_logs/learning_curve_20261204")
    artifact.mkdir(exist_ok=False)
    logs.mkdir(exist_ok=False)
    base = "agent_order/artifacts/sft_epoch1_server_20261128/order_sft_pilot_768.pth"
    source = Path("agent_order/artifacts/mixture_t0_20261204")
    data = Path("agent_order/artifacts/sft_v1_20261127")
    try:
        cmd = [sys.executable, "-u", "-m", "agent_order.sft_pilot", "--weight", base,
               "--expected-weight-sha256", "6e09b97ae6bfb3e36a550d4c0e62b44d19d1f56ef7874fd7799adebef92eee88",
               "--data", str(source / "train_sft.jsonl"), "--manifest", str(source / "manifest.json"),
               "--output-dir", str(artifact / "training"), "--steps", "300", "--sample-count", "1200",
               "--batch-size", "4", "--max-seq-len", "1536", "--learning-rate", "1e-6", "--seed", "20261204",
               "--checkpoint-steps", "25", "50", "100", "200", "300", "--log-interval", "50"]
        (logs / "command.json").write_text(json.dumps({"command": cmd, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}, indent=2))
        with (logs / "train.log").open("w", encoding="utf-8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        tasks = [Task(**r) for r in read(data / "validation_tasks.jsonl")]
        # Chosen by family and file order only, not by model success.
        subset = [t for family in FAMILIES for t in [t for t in tasks if t.family == family][:5]]
        assert len(subset) == 30
        samples = read(data / "validation_sft.jsonl")
        assert len(samples) == 100
        (artifact / "evaluation_config.json").write_text(json.dumps({"subset_ids": [t.task_id for t in subset],
            "loss_samples": 100, "limits": vars(Limits()), "note": "teacher-forced loss uses reference history; live tasks use model-generated history"}, indent=2))
        results = []
        for step in (0, 25, 50, 100, 200, 300):
            weight = Path(base) if step == 0 else artifact / f"training/step_{step:04d}.pth"
            policy = MiniMindPolicy(weight, "cuda")
            loss = loss_probe(policy, samples)
            records = []
            with (artifact / f"step_{step:04d}_traces.jsonl").open("w", encoding="utf-8") as f:
                for task in subset:
                    r = run_task(task, policy, Limits())
                    records.append(r)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
            result = {"step": step, "weight_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
                      "loss": loss, "subset_successes": sum(r["task_success"] for r in records),
                      "subset_correct_first_entity": sum(entity_choice(r, r["task"]["target_order"]) == r["task"]["target_order"] for r in records),
                      "errors": dict(Counter(r["first_error"]["type"] for r in records if r["first_error"]))}
            results.append(result)
            (logs / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            with (logs / "progress.log").open("a", encoding="utf-8") as f:
                f.write(json.dumps(result) + "\n")
            del policy
            torch.cuda.empty_cache()
        # Select once by live subset score (ties choose earliest), then check full validation.
        best = max((r for r in results if r["step"] > 0), key=lambda r: (r["subset_successes"], -r["step"]))
        best_step = best["step"]
        cmd = [sys.executable, "-u", "-m", "agent_order.evaluate", "--weight", str(artifact / f"training/step_{best_step:04d}.pth"),
               "--tasks-file", str(data / "validation_tasks.jsonl"), "--count", "100", "--output-dir", str(artifact / "selected_validation100"), "--device", "cuda"]
        with (logs / "selected_eval.log").open("w", encoding="utf-8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        full = json.loads((artifact / "selected_validation100/summary.json").read_text())
        lines = ["# SFT续训学习曲线（2026-12-04）", "", "同57/100起点、原数据回放1200次、batch4、LR1e-6、300步；仅保存中间权重，不重置优化器。",
                 "每个检查点用100条验证参考轨迹测teacher-forced loss，另用固定分层30条任务测交互成功。", "",
                 "|更新步|交互成功/30|首次定位正确/30|订单ID NLL|其他token NLL|ID token准确率|",
                 "|---:|---:|---:|---:|---:|---:|"]
        for r in results:
            lines.append(f"|{r['step']}|{r['subset_successes']}|{r['subset_correct_first_entity']}|{r['loss']['order_id']['nll']:.6f}|{r['loss']['other']['nll']:.6f}|{r['loss']['order_id']['token_accuracy']:.2%}|")
        lines += ["", f"子集分数最高（同分选更早）的续训检查点为{best_step}步，完整验证集为{full['successes']}/100，起点57/100。",
                  "30题选点与100题复核重叠，因此不是独立确认；不作测试成绩。原始测试集未使用。",
                  "ID loss按assistant中order_id字段的值对应token计算，跨边界token按重叠计入；包含工具参数与最终答案ID。",
                  "其他token包含JSON结构、工具名、状态字段等，不能单独称作状态推理指标。",
                  "Teacher-forced给定正确历史，不能用低loss直接证明自主定位能力；首次实体指标只统计首个非list调用。",
                  "本轮只保存纯权重，无法凭这些文件精确恢复优化器。训练耗时含保存开销，不作为batch速度比较。",
                  f"全部权重、loss、模型轨迹和配置：`{artifact}`。"]
        (logs / "selected_full_summary.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
        report = "\n".join(lines) + "\n"
        (logs / "report.md").write_text(report, encoding="utf-8")
        with Path("experiment_logs/history.md").open("a", encoding="utf-8") as f:
            f.write("\n\n" + report)
        print(report, flush=True)
    except BaseException as exc:
        (logs / "failure.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
