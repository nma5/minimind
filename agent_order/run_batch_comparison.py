"""Sequential matched-budget batch comparison; run from the server repository."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    logdir = root / "experiment_logs" / "batch_comparison_20261204"
    logdir.mkdir(parents=True, exist_ok=False)
    base = "agent_order/artifacts/sft_epoch1_server_20261128/order_sft_pilot_768.pth"
    data = "agent_order/artifacts/sft_v1_20261127"
    base_sha = "6e09b97ae6bfb3e36a550d4c0e62b44d19d1f56ef7874fd7799adebef92eee88"
    results = []

    def run(args, label):
        cmd = [sys.executable, "-u", "-m", *args]
        with (logdir / "commands.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "label": label, "command": cmd,
                                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
        with (logdir / f"{label}.log").open("w", encoding="utf-8") as output:
            subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT, check=True)

    try:
        for batch, accumulation in ((1, 4), (4, 1)):
            name = f"paired_b{batch}_a{accumulation}_300_20261204"
            train_dir = f"agent_order/artifacts/{name}"
            eval_dir = f"agent_order/artifacts/{name}_validation100"
            run(["agent_order.sft_pilot", "--weight", base, "--expected-weight-sha256", base_sha,
                 "--data", f"{data}/train_sft.jsonl", "--manifest", f"{data}/manifest.json",
                 "--output-dir", train_dir, "--steps", "300", "--batch-size", str(batch),
                 "--accumulation-steps", str(accumulation), "--max-seq-len", "1536",
                 "--learning-rate", "3e-6", "--seed", "20261204", "--log-interval", "50"],
                f"b{batch}_train")
            run(["agent_order.evaluate", "--weight", f"{train_dir}/order_sft_pilot_768.pth",
                 "--tasks-file", f"{data}/validation_tasks.jsonl", "--count", "100",
                 "--output-dir", eval_dir, "--device", "cuda"], f"b{batch}_eval")
            run(["agent_order.analyze_badcases", "--run-dir", eval_dir], f"b{batch}_badcases")
            train = json.loads(Path(train_dir, "report.json").read_text())
            evaluation = json.loads(Path(eval_dir, "summary.json").read_text())
            results.append({"batch": batch, "accumulation": accumulation, "train": train,
                            "evaluation": evaluation, "train_dir": train_dir, "eval_dir": eval_dir})
        assert results[0]["train"]["processed_samples"] == results[1]["train"]["processed_samples"] == 1200
        assert results[0]["train"]["supervised_tokens"] == results[1]["train"]["supervised_tokens"]
        trace_rows = lambda p: [json.loads(x) for x in Path(p, "traces.jsonl").read_text().splitlines()]
        base_rows = trace_rows("agent_order/artifacts/sft_epoch1_server_validation100_20261128")
        base_by_id = {r["task"]["task_id"]: r for r in base_rows}
        for result in results:
            rows = trace_rows(result["eval_dir"])
            assert {r["task"]["task_id"] for r in rows} == set(base_by_id)
            result["base_fail_to_success"] = sum(r["task_success"] and not base_by_id[r["task"]["task_id"]]["task_success"] for r in rows)
            result["base_success_to_fail"] = sum(not r["task_success"] and base_by_id[r["task"]["task_id"]]["task_success"] for r in rows)
        (logdir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        lines = ["# Batch配对实验（2026-12-04）", "", "同一57/100权重，原始训练集，LR=3e-6，300次更新，有效batch4，1200条样本呈现，长度1536。",
                 "按整组监督token加权loss，采样器独立固定seed；与12月1日旧实现分开比较。", "",
                 "|micro-batch|累积|验证成功/100|耗时秒|显存MiB|样本/秒|基线失败转成功|基线成功转失败|",
                 "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in results:
            t, e = r["train"], r["evaluation"]
            lines.append(f"|{r['batch']}|{r['accumulation']}|{e['successes']}|{t['seconds_total']:.2f}|{t['peak_torch_allocated_mib']:.2f}|{t['samples_per_second']:.2f}|{r['base_fail_to_success']}|{r['base_success_to_fail']}|")
        lines += ["", "这是单种子合成验证集结果，不是独立测试成绩，也不能证明统计显著性。吞吐受共享服务器负载影响。",
                  "旧版按微批均值累积会使不同长度样本权重不同，之前差异不能只归因于显卡数值精度。", "",
                  "输出目录：", *[f"- `{r['train_dir']}`；`{r['eval_dir']}`" for r in results]]
        (logdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with (root / "experiment_logs/history.md").open("a", encoding="utf-8") as f:
            f.write("\n\n" + "\n".join(lines) + "\n")
        print(json.dumps(results, indent=2), flush=True)
    except BaseException as exc:
        (logdir / "failure.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
