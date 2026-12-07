"""Replicate the full-budget scale study with a second seed, after GPU preflight."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from .run_data_scale import read, sha, metrics
from .run_data_scale_full_epoch import exposure_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    logs = Path("experiment_logs/seed_replication_20261205")
    folder = Path("agent_order/artifacts/seed_replication_20261205")
    logs.mkdir(parents=True, exist_ok=True)
    source = Path("agent_order/artifacts/data_scale_20261204")
    previous_logs = Path("experiment_logs/data_scale_full_epoch_20261204")
    previous_design = json.loads((previous_logs / "design.json").read_text())
    previous_results = json.loads((previous_logs / "results.json").read_text())
    base = Path(previous_design["base_weight"])
    assert sha(base) == previous_design["base_sha256"]
    assert sha(source / "validation200_tasks.jsonl") == previous_design["validation200_sha256"]
    manifests = {}
    for n in (1000, 10000):
        manifest = json.loads((source / f"n{n}/manifest.json").read_text())
        digest = sha(source / f"n{n}/train_sft.jsonl")
        assert digest == manifest["file_sha256"]["train_sft.jsonl"]
        assert digest == previous_design["datasets"][str(n)]["file_sha256"]["train_sft.jsonl"]
        assert len(read(source / f"n{n}/train_sft.jsonl")) == n
        manifests[n] = manifest
    assert read(source / "n1000/train_sft.jsonl") == read(source / "n10000/train_sft.jsonl")[:1000]
    design = {"date": "2026-12-05", "seed": 20261205, "previous_seed": previous_design["seed"],
              "gpu": args.gpu, "sizes": [1000, 10000], "updates": 2500, "batch_size": 4,
              "learning_rate": 3e-6, "max_seq_len": 1536, "presentations": 10000,
              "base_weight": str(base), "base_sha256": sha(base), "datasets": manifests,
              "validation200_sha256": sha(source / "validation200_tasks.jsonl"),
              "selection": "evaluate predeclared final checkpoints, no early-checkpoint selection",
              "scope": "training and sampler seed change only; same fixed pools and evaluation tasks",
              "limitation": "two seeds only, synthetic development sets, no frozen test scoring"}
    config_path = logs / "design.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == json.loads(json.dumps(design)), "Existing design differs"
    config_path.write_text(json.dumps(design, indent=2), encoding="utf-8")

    def progress(message):
        with (logs / "progress.log").open("a", encoding="utf-8") as f:
            f.write(datetime.now(timezone.utc).isoformat() + " " + message + "\n")

    progress("PREPARED: W0, both dataset SHA values, validation SHA and nesting verified")
    if args.prepare_only:
        print("Prepared and audited only; no training/evaluation launched.", flush=True)
        return
    # Do not override shared-system drivers or run on another job's busy device.
    gpu = subprocess.run(["nvidia-smi", f"--id={args.gpu}",
                          "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True)
    if gpu.returncode:
        error = "GPU preflight failed: " + gpu.stdout + gpu.stderr
        (logs / "preflight_failure.txt").write_text(error, encoding="utf-8")
        progress("NOT_STARTED: nvidia-smi unavailable")
        raise RuntimeError(error)
    fields = [int(x.strip()) for x in gpu.stdout.strip().split(",")]
    if fields[1] > 1000 or fields[2] > 10:
        progress("NOT_STARTED: selected GPU is busy: " + gpu.stdout.strip())
        raise RuntimeError("Selected GPU is occupied; choose an idle GPU explicitly")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    probe = subprocess.run([sys.executable, "-c", "import torch; assert torch.cuda.is_available(); print(torch.ones(1,device='cuda').item())"],
                           capture_output=True, text=True, env=os.environ.copy())
    if probe.returncode:
        (logs / "preflight_failure.txt").write_text(probe.stdout + probe.stderr, encoding="utf-8")
        progress("NOT_STARTED: CUDA allocation failed")
        raise RuntimeError("CUDA probe failed; see preflight_failure.txt")
    folder.mkdir(exist_ok=False)

    def run(arguments, label):
        cmd = [sys.executable, "-u", "-m", *arguments]
        with (logs / "commands.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"command": cmd, "label": label, "gpu": args.gpu}) + "\n")
        progress("START " + label)
        with (logs / f"{label}.log").open("w", encoding="utf-8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        progress("DONE " + label)

    try:
        results = []
        for n in (1000, 10000):
            path = folder / f"n{n}"
            path.mkdir()
            run(["agent_order.sft_pilot", "--weight", str(base), "--expected-weight-sha256", design["base_sha256"],
                 "--data", str(source / f"n{n}/train_sft.jsonl"), "--manifest", str(source / f"n{n}/manifest.json"),
                 "--output-dir", str(path / "training"), "--steps", "2500", "--batch-size", "4",
                 "--learning-rate", "3e-6", "--seed", "20261205", "--max-seq-len", "1536",
                 "--checkpoint-steps", "1000", "1500", "2000", "--log-interval", "250"], f"n{n}_train")
            train = json.loads((path / "training/report.json").read_text())
            audit = exposure_audit(json.loads((path / "training/sample_indices.json").read_text()), n)
            assert train["unique_samples_seen"] == n and train["skipped_updates"] == 0
            assert train["strict_reload"] and train["training_data_sha256"] == manifests[n]["file_sha256"]["train_sft.jsonl"]
            (path / "exposure_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
            run(["agent_order.evaluate", "--weight", str(path / "training/order_sft_pilot_768.pth"),
                 "--tasks-file", str(source / "validation200_tasks.jsonl"), "--count", "200",
                 "--output-dir", str(path / "validation200"), "--device", "cuda"], f"n{n}_eval")
            run(["agent_order.analyze_badcases", "--run-dir", str(path / "validation200")], f"n{n}_badcases")
            records = read(path / "validation200/traces.jsonl")
            assert [r["task"] for r in records] == read(source / "validation200_tasks.jsonl")
            results.append({"n": n, "training": train, "exposure": audit,
                            "old_validation": metrics(records[:100]), "fresh_validation": metrics(records[100:])})
            (logs / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        lines = ["# 第二种子复现（2026-12-05）", "", "与上轮仅训练/采样seed不同；W0、嵌套数据池、预算、预处理、解码和200条任务完全相同。",
                 "|数据池|种子|旧验证/100|新验证/100|", "|---:|---:|---:|---:|"]
        for n in (1000, 10000):
            for seed, rs in ((20261204, previous_results), (20261205, results)):
                r = next(r for r in rs if r["n"] == n)
                lines.append(f"|{n}|{seed}|{r['old_validation']['successes']}|{r['fresh_validation']['successes']}|")
        lines += ["", "仅2个种子，仍是合成开发验证集，不能证明统计显著性或真实业务泛化。冻结测试集未使用。",
                  "未覆盖上轮候选权重；所有新权重保留为独立实验，晋级需结合两种子共同趋势。"]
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
