"""Same scene/request budget: random-with-replacement vs complete permutation coverage."""
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from .build_sft import export_sample, fingerprint, validate_tokens
from .diagnose_order_agent import entity_choice
from .tasks import Task


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]


def write_rows(path, data):
    Path(path).write_bytes(("\n".join(json.dumps(r, ensure_ascii=False) for r in data) + "\n").encode("utf-8"))


def choose_permutations(n_requests, seed=20261207):
    rng = random.Random(seed)
    return [rng.randrange(6) for _ in range(n_requests * 6)]


def main():
    import datasets  # noqa: F401
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    folder = Path("agent_order/artifacts/permutation_coverage_20261204")
    logs = Path("experiment_logs/permutation_coverage_20261204")
    folder.mkdir(exist_ok=False)
    logs.mkdir(exist_ok=False)
    source = Path("agent_order/artifacts/disambiguation_20261204")
    try:
        def run(args, label):
            cmd = [sys.executable, "-u", "-m", *args]
            with (logs / "commands.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "label": label, "command": cmd,
                                    "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
            with (logs / f"{label}.log").open("w", encoding="utf-8") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)

        tasks = [Task(**r) for r in rows(source / "grouped_tasks.jsonl")]
        balanced = rows(source / "grouped_sft.jsonl")
        assert len(tasks) == len(balanced) == 600
        original_combined = rows(source / "train_sft.jsonl")
        order = list(range(1200))
        random.Random(20261206).shuffle(order)
        unshuffled = {original_index: original_combined[pos] for pos, original_index in enumerate(order)}
        assert [unshuffled[i] for i in range(600, 1200)] == balanced
        replay_samples = [unshuffled[i] for i in range(600)]
        random_samples, random_tasks, positions = [], [], []
        selection = choose_permutations(100)
        for group in range(100):
            start = group * 6
            block = tasks[start:start+6]
            assert len({t.prompt for t in block}) == 1
            assert len({t.target_order for t in block}) == 1
            assert all(t.initial_state == block[0].initial_state for t in block)
            for i in range(6):
                selected = selection[start+i]
                task = copy.deepcopy(block[selected])
                sample, _ = export_sample(task)
                assert sample == balanced[start+selected]
                task.task_id = f"coverage_random_g{group}_r{i}"
                random_tasks.append(task.to_dict())
                random_samples.append(sample)
                visible = [k for k, v in task.initial_state.items() if v["user_id"] == task.user_id]
                positions.append(visible.index(task.target_order)+1)
        tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
        qa = validate_tokens(random_samples, tokenizer, 1536)
        combined = replay_samples + random_samples
        random.Random(20261206).shuffle(combined)
        write_rows(folder / "train_sft.jsonl", combined)
        write_rows(folder / "random_tasks.jsonl", random_tasks)
        from dataset.lm_dataset import SFTDataset
        fmt = SFTDataset.__new__(SFTDataset)
        fmt.tokenizer = tokenizer
        max_tokens = max(len(tokenizer(fmt.create_chat_prompt(r["conversations"])).input_ids) for r in combined)
        assert max_tokens <= 1536
        assert Counter(t.prompt for t in tasks) == Counter(t["prompt"] for t in random_tasks)
        assert Counter(t.family for t in tasks) == Counter(t["family"] for t in random_tasks)
        expected_sha = "84e288dc877890fe542407508a459409a6175abaad02944df2a927899a559191"
        assert hashlib.sha256((source / "train_sft.jsonl").read_bytes()).hexdigest() == expected_sha
        audit = {"same_scenes": 50, "same_requests": 100, "presentations_per_request": 6,
                 "same_original_replay_presentations": 600, "sampling_seed": 20261207,
                 "random_unique_request_permutations": len({fingerprint(r) for r in random_samples}),
                 "balanced_unique_request_permutations": len({fingerprint(r) for r in balanced}),
                 "unique_per_request": dict(Counter(len(set(selection[g*6:g*6+6])) for g in range(100))),
                 "random_target_positions": dict(Counter(positions)), "balanced_target_positions": {1: 200, 2: 200, 3: 200},
                 "label_and_length_qa": qa, "selection": selection,
                 "limitation": "random-with-replacement has duplicates by design; lower coverage is the intervention"}
        (folder / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        manifest = {"file_sha256": {"train_sft.jsonl": hashlib.sha256((folder / "train_sft.jsonl").read_bytes()).hexdigest()},
                    "splits": {"train": {"max_tokens": max_tokens}}}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        run(["agent_order.sft_pilot", "--weight", "agent_order/artifacts/sft_epoch1_server_20261128/order_sft_pilot_768.pth",
             "--expected-weight-sha256", "6e09b97ae6bfb3e36a550d4c0e62b44d19d1f56ef7874fd7799adebef92eee88",
             "--data", str(folder / "train_sft.jsonl"), "--manifest", str(folder / "manifest.json"),
             "--output-dir", str(folder / "training"), "--steps", "300", "--batch-size", "4", "--sample-count", "1200",
             "--learning-rate", "1e-6", "--max-seq-len", "1536", "--seed", "20261204", "--log-interval", "50"], "random_train")
        for label, task_file, count in (("validation100", "agent_order/artifacts/sft_v1_20261127/validation_tasks.jsonl", 100),
                                        ("permutation120", str(source / "diagnostic_tasks.jsonl"), 120)):
            run(["agent_order.evaluate", "--weight", str(folder / "training/order_sft_pilot_768.pth"),
                 "--tasks-file", task_file, "--count", str(count), "--output-dir", str(folder / label), "--device", "cuda"], label)
        run(["agent_order.analyze_badcases", "--run-dir", str(folder / "validation100")], "badcases")
        train = json.loads((folder / "training/report.json").read_text())
        balanced_train = json.loads((source / "training/report.json").read_text())
        for key in ("base_weight_sha256", "steps", "effective_batch_size", "learning_rate", "sampler_seed",
                    "processed_samples", "supervised_tokens", "fixed_order", "max_seq_len"):
            assert train[key] == balanced_train[key], key
        result = []
        for name, trace_path, eval_path, config in (
            ("base", Path("agent_order/artifacts/diagnosis_20261204/permutations.jsonl"), Path("agent_order/artifacts/sft_epoch1_server_validation100_20261128"), None),
            ("balanced", source / "grouped_permutation120/traces.jsonl", source / "validation100", balanced_train),
            ("random", folder / "permutation120/traces.jsonl", folder / "validation100", train)):
            records = rows(trace_path)
            if name == "base":
                records = [r["trace"] for r in records]
            by_parent = {}
            for r in records:
                parent = r["task"]["task_id"].rsplit("_perm", 1)[0]
                by_parent.setdefault(parent, []).append(r)
            result.append({"name": name, "validation": json.loads((eval_path / "summary.json").read_text()),
                           "permutation_successes": sum(r["task_success"] for r in records),
                           "first_entity_correct": sum(entity_choice(r, r["task"]["target_order"]) == r["task"]["target_order"] for r in records),
                           "robust_parents": sum(all(r["task_success"] for r in rs) for rs in by_parent.values()), "training": config})
        (logs / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        lines = ["# 同场景排列覆盖对照（2026-12-04）", "", "随机有放回排列与完整均衡排列：同50场景、100请求、每请求6次，600原数据回放相同。",
                 "batch4、LR1e-6、300次更新、1200样本呈现、监督token预算相同。完整排列精确复用上轮检查点。", "",
                 "|模型|验证集/100|排列诊断/120|首次定位/120|全部排列正确母题/20|", "|---|---:|---:|---:|---:|"]
        for r in result:
            lines.append(f"|{r['name']}|{r['validation']['successes']}|{r['permutation_successes']}|{r['first_entity_correct']}|{r['robust_parents']}|")
        lines += ["", f"随机组独立请求-排列组合{audit['random_unique_request_permutations']}种，均衡组600种。",
                  "独立母场景数量和请求相同；随机组的重复率与目标位置覆盖不同，这是本轮操纵的变量。",
                  "这是单训练seed、单排列采样seed的开发集实验，不能证明统计显著性，未对封存测试集评分。",
                  f"数据、清单、检查点、训练和评测原始轨迹：`{folder}`。"]
        text = "\n".join(lines) + "\n"
        (logs / "report.md").write_text(text, encoding="utf-8")
        with Path("experiment_logs/history.md").open("a", encoding="utf-8") as f:
            f.write("\n\n" + text)
        print(text, flush=True)
    except BaseException as exc:
        (logs / "failure.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
