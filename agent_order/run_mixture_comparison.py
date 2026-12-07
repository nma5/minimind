"""Replay-data ratio experiment from a shared SFT checkpoint, with executable data QA."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from .build_sft import candidates, export_sample, fingerprint, group_key, group_split, state_key, validate_tokens
from .tasks import Task


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import datasets  # noqa: F401
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    logs = root / "experiment_logs/mixture_comparison_20261204"
    logs.mkdir(parents=True, exist_ok=False)

    def run(arguments, label):
        cmd = [sys.executable, "-u", "-m", *arguments]
        with (logs / "commands.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "label": label, "command": cmd,
                                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
        with (logs / f"{label}.log").open("w", encoding="utf-8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)

    try:
        data = Path("agent_order/artifacts/sft_v1_20261127")
        original = read_rows(data / "train_sft.jsonl")
        base_tasks = [Task(**r) for r in read_rows(data / "train_tasks.jsonl")]
        targeted_path = Path("agent_order/artifacts/targeted_sft_v1_20261201b/targeted_train_sft.jsonl")
        expected_sha = "ee4b669feb98c54593aa3816cff3385832ff887b531d0945de71be16594bc4c3"
        assert digest(targeted_path) == expected_sha
        targeted = read_rows(targeted_path)
        # Reconstruct and verify the previously generated records, not just trust the manifest.
        quotas = {"cancel_by_attributes": 100, "reject_shipped": 50, "already_cancelled": 50,
                  "shipping_by_attributes": 50, "recover_query_timeout": 50}
        used, groups, states, chosen = Counter(), set(), set(), []
        for task in candidates(500000):
            if task.family not in quotas or used[task.family] >= quotas[task.family] or group_split(task) != "train":
                continue
            group, state = fingerprint(group_key(task)), state_key(task)
            if group in groups or state in states:
                continue
            groups.add(group)
            states.add(state)
            used[task.family] += 1
            chosen.append(task)
            if len(chosen) == 300:
                break
        assert [export_sample(t)[0] for t in chosen] == targeted
        heldout = [Task(**r) for s in ("validation", "test") for r in read_rows(data / f"{s}_tasks.jsonl")]
        # Held-out metadata is used only to exclude overlaps. No reference outputs are trained.
        audits = {
            "heldout_group_overlap": len(groups & {fingerprint(group_key(t)) for t in heldout}),
            "heldout_prompt_overlap": len({t.prompt for t in chosen} & {t.prompt for t in heldout}),
            "heldout_state_overlap": len(states & {state_key(t) for t in heldout}),
            "heldout_seed_overlap": len({t.seed for t in chosen} & {t.seed for t in heldout}),
            "original_exact_sample_overlap": len({fingerprint(r) for r in targeted} & {fingerprint(r) for r in original})}
        assert not any(audits.values()), audits
        tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
        stats = validate_tokens(targeted, tokenizer, 1536)
        (logs / "data_audit.json").write_text(json.dumps({"overlaps": audits, "targeted": stats,
            "families": dict(used), "reexecuted_and_matched_samples": 300}, indent=2), encoding="utf-8")
        # Original pool ordering is shared: each ratio uses a prefix of the same cyclic shuffle.
        def indices(size, n, seed):
            rng, result = random.Random(seed), []
            while len(result) < n:
                chunk = list(range(size))
                rng.shuffle(chunk)
                result.extend(chunk)
            return result[:n]
        original_order, targeted_order = indices(len(original), 1200, 20261204), indices(len(targeted), 1200, 20261205)
        results = []
        base = "agent_order/artifacts/sft_epoch1_server_20261128/order_sft_pilot_768.pth"
        base_sha = "6e09b97ae6bfb3e36a550d4c0e62b44d19d1f56ef7874fd7799adebef92eee88"
        for percent in (0, 25, 50):
            name = f"mixture_t{percent}_20261204"
            path = Path(f"agent_order/artifacts/{name}")
            path.mkdir(exist_ok=False)
            n_target = 1200 * percent // 100
            selection = [("original", i) for i in original_order[:1200-n_target]] + [("targeted", i) for i in targeted_order[:n_target]]
            random.Random(20261206).shuffle(selection)
            samples = [(original if source == "original" else targeted)[i] for source, i in selection]
            training = path / "train_sft.jsonl"
            training.write_bytes(("\n".join(json.dumps(r, ensure_ascii=False) for r in samples) + "\n").encode("utf-8"))
            # Exact full-template lengths; no reliance on the old hard-coded max_tokens.
            sample_map = {fingerprint(r): r for r in samples}
            from dataset.lm_dataset import SFTDataset
            formatter = SFTDataset.__new__(SFTDataset)
            formatter.tokenizer = tokenizer
            maximum = max(len(tokenizer(formatter.create_chat_prompt(r["conversations"])).input_ids) for r in sample_map.values())
            assert maximum <= 1536
            manifest = {"file_sha256": {training.name: digest(training)}, "splits": {"train": {"max_tokens": maximum}},
                        "targeted_percent": percent, "presentations": 1200, "unique_samples": len(sample_map),
                        "selection": selection, "limitation": "sample budget matched; supervised token budget varies with task mix"}
            (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            train_path = str(path / "training")
            eval_path = str(path / "validation100")
            run(["agent_order.sft_pilot", "--weight", base, "--expected-weight-sha256", base_sha,
                 "--data", str(training), "--manifest", str(path / "manifest.json"), "--output-dir", train_path,
                 "--batch-size", "4", "--accumulation-steps", "1", "--steps", "300", "--sample-count", "1200",
                 "--learning-rate", "1e-6", "--max-seq-len", "1536", "--seed", "20261204", "--log-interval", "50"], f"t{percent}_train")
            run(["agent_order.evaluate", "--weight", f"{train_path}/order_sft_pilot_768.pth",
                 "--tasks-file", str(data / "validation_tasks.jsonl"), "--count", "100",
                 "--output-dir", eval_path, "--device", "cuda"], f"t{percent}_eval")
            run(["agent_order.analyze_badcases", "--run-dir", eval_path], f"t{percent}_badcases")
            results.append({"targeted_percent": percent, "train": json.loads(Path(train_path, "report.json").read_text()),
                            "evaluation": json.loads(Path(eval_path, "summary.json").read_text()), "path": str(path)})
            (logs / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        lines = ["# SFT混合比例对照（2026-12-04）", "", "共同57/100起点，batch4，LR1e-6，300次更新，1200条样本呈现；固定100条验证任务。",
                 "预算按样本与更新数匹配；监督token数随任务配比变化，见results.json。单seed、共享模板、未用冻结测试集评分。", "",
                 "|定向比例|成功/100|监督token|耗时秒|峰值MiB|", "|---:|---:|---:|---:|---:|"]
        for r in results:
            t = r["train"]
            lines.append(f"|{r['targeted_percent']}%|{r['evaluation']['successes']}|{t['supervised_tokens']}|{t['seconds_total']:.2f}|{t['peak_torch_allocated_mib']:.2f}|")
        lines += ["", *[f"- `{r['path']}`：training/存权重、日志与报告；validation100/存原始轨迹、评分和badcase。" for r in results],
                  "", "定向数据是旧错误类别驱动的家族重采样，未新增任务结构，不能据此归因到某个能力机制。"]
        (logs / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with (root / "experiment_logs/history.md").open("a", encoding="utf-8") as f:
            f.write("\n\n" + "\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)
    except BaseException as exc:
        (logs / "failure.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
