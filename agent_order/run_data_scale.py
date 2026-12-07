"""Nested independent-scene SFT scale study with a pre-frozen fresh validation set."""
from collections import Counter, deque
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .build_sft import (audit_splits, candidates, export_sample, fingerprint,
                        group_key, group_split, select_tasks, validate_tokens)
from .diagnose_order_agent import entity_choice
from .tasks import Task, FAMILIES, generate_tasks


def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_bytes(("\n".join(json.dumps(x, ensure_ascii=False) for x in data) + "\n").encode("utf-8"))


def valid_request(t):
    target = t.initial_state[t.target_order]
    if t.intent == "detail":
        return t.target_order in t.prompt
    return target["product"] in t.prompt and target["created_at"] in t.prompt


def balanced_prefix(tasks, count):
    queues = {family: deque(t for t in tasks if t.family == family) for family in FAMILIES}
    result = []
    while len(result) < count:
        for family in FAMILIES:
            if queues[family] and len(result) < count:
                result.append(queues[family].popleft())
        if not any(queues.values()) and len(result) < count:
            raise ValueError("Not enough tasks")
    return result


def fresh_validation(blocked_tasks, count=100):
    blocked_groups = {fingerprint(group_key(t)) for t in blocked_tasks}
    blocked_prompts = {t.prompt for t in blocked_tasks}
    selected, groups, prompts, used = [], set(), set(), Counter()
    quotas = {f: count // 6 + (i < count % 6) for i, f in enumerate(FAMILIES)}
    for attempt, t in enumerate(candidates(3000000)):
        if attempt > 300000:
            raise ValueError("Fresh validation quotas not filled")
        key = fingerprint(group_key(t))
        if (group_split(t) != "validation" or not valid_request(t)
                or used[t.family] >= quotas[t.family] or key in blocked_groups | groups
                or t.prompt in blocked_prompts | prompts):
            continue
        t.task_id = f"scale_fresh_{t.seed}_{t.family}"
        selected.append(t)
        groups.add(key)
        prompts.add(t.prompt)
        used[t.family] += 1
        if len(selected) == count:
            return selected
    raise AssertionError("Unreachable")


def metrics(records):
    return {"tasks": len(records), "successes": sum(r["task_success"] for r in records),
            "first_entity_correct": sum(entity_choice(r, r["task"]["target_order"]) == r["task"]["target_order"] for r in records),
            "errors": dict(Counter(r["first_error"]["type"] for r in records if r["first_error"])),
            "by_family": {f: {"tasks": sum(r["task"]["family"] == f for r in records),
                              "successes": sum(r["task"]["family"] == f and r["task_success"] for r in records)} for f in FAMILIES}}


def main():
    import datasets  # noqa: F401
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    folder = Path("agent_order/artifacts/data_scale_20261204")
    logs = Path("experiment_logs/data_scale_20261204")
    folder.mkdir(exist_ok=False)
    logs.mkdir(exist_ok=False)

    def progress(message):
        with (logs / "progress.log").open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")

    def run(args, label):
        cmd = [sys.executable, "-u", "-m", *args]
        with (logs / "commands.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "label": label, "command": cmd,
                                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
        progress("START " + label)
        with (logs / f"{label}.log").open("w", encoding="utf-8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        progress("DONE " + label)

    try:
        data = Path("agent_order/artifacts/sft_v1_20261127")
        old = [Task(**r) for r in read(data / "validation_tasks.jsonl")]
        frozen = [Task(**r) for r in read(data / "test_tasks.jsonl")]
        fresh = fresh_validation(old + frozen + generate_tasks(30, 42))
        # Oversample before filtering the rare sequential date-replacement artefact.
        candidate_tasks = select_tasks({"train": 11000}, seed=2000000,
                                      baseline_tasks=old + fresh + frozen + generate_tasks(30, 42))["train"]
        valid = [t for t in candidate_tasks if valid_request(t)]
        train = balanced_prefix(valid, 10000)
        for i, t in enumerate(train):
            t.task_id = f"scale_train_{i:05d}_{t.seed}_{t.family}"
        cross = audit_splits({"train": train, "old_validation": old, "fresh_validation": fresh, "test_metadata": frozen})
        tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
        progress("Execute and label-audit 10000 training tasks")
        samples, references = [], []
        for index, t in enumerate(train):
            sample, reference = export_sample(t)
            samples.append(sample)
            references.append(reference)
            if (index + 1) % 1000 == 0:
                progress(f"replayed {index+1}/10000")
        assert len({fingerprint(r) for r in samples}) == 10000
        qa = validate_tokens(samples, tokenizer, 1536)
        fresh_samples = [export_sample(t)[0] for t in fresh]
        fresh_qa = validate_tokens(fresh_samples, tokenizer, 1536)
        write(folder / "fresh_validation_tasks.jsonl", [t.to_dict() for t in fresh])
        write(folder / "fresh_validation_sft.jsonl", fresh_samples)
        write(folder / "validation200_tasks.jsonl", [t.to_dict() for t in old + fresh])
        write(folder / "train10000_tasks.jsonl", [t.to_dict() for t in train])
        write(folder / "train10000_references.jsonl", references)
        nested = {}
        for n in (1000, 3000, 10000):
            path = folder / f"n{n}"
            path.mkdir()
            write(path / "train_sft.jsonl", samples[:n])
            manifest = {"file_sha256": {"train_sft.jsonl": sha(path / "train_sft.jsonl")},
                        "splits": {"train": {"max_tokens": qa["max_tokens"]}},
                        "samples": n, "families": dict(Counter(t.family for t in train[:n])),
                        "independent_states": n, "unique_attribute_groups": len({fingerprint(group_key(t)) for t in train[:n]})}
            (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            nested[n] = manifest
        design = {"sizes": [1000, 3000, 10000], "updates": 1000, "batch_size": 4,
                  "sample_presentations_per_arm": 4000, "learning_rate": 3e-6, "seed": 20261204,
                  "nested": True, "new_validation_frozen_before_training_sha256": sha(folder / "fresh_validation_tasks.jsonl"),
                  "cross_split_audit": cross, "training_token_qa": qa, "fresh_validation_qa": fresh_qa,
                  "request_mismatch_filtered": len(candidate_tasks)-len(valid), "datasets": nested,
                  "limitations": ["shared templates and tool schema", "fixed update/sample/padded-token budget, supervised tokens differ",
                                  "10000 arm sees 4000 distinct samples, not all 10000", "fresh validation synthetic, not real-business or final test"]}
        (logs / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
        progress("Data frozen and all QA passed")
        base = "agent_order/artifacts/weights/full_sft_768.pth"
        # Both W0 and historical SFT baseline get this same newly frozen validation set.
        for label, weight, task_file, count in (
            ("w0", base, str(folder / "validation200_tasks.jsonl"), 200),
            ("historical57_fresh", "agent_order/artifacts/sft_epoch1_server_20261128/order_sft_pilot_768.pth", str(folder / "fresh_validation_tasks.jsonl"), 100)):
            run(["agent_order.evaluate", "--weight", weight, "--tasks-file", task_file, "--count", str(count),
                 "--output-dir", str(folder / label), "--device", "cuda"], label)
        results = []
        for n in (1000, 3000, 10000):
            path = folder / f"n{n}"
            run(["agent_order.sft_pilot", "--weight", base, "--data", str(path / "train_sft.jsonl"),
                 "--manifest", str(path / "manifest.json"), "--output-dir", str(path / "training"),
                 "--steps", "1000", "--batch-size", "4", "--learning-rate", "3e-6",
                 "--seed", "20261204", "--max-seq-len", "1536", "--log-interval", "100"], f"n{n}_train")
            run(["agent_order.evaluate", "--weight", str(path / "training/order_sft_pilot_768.pth"),
                 "--tasks-file", str(folder / "validation200_tasks.jsonl"), "--count", "200",
                 "--output-dir", str(path / "validation200"), "--device", "cuda"], f"n{n}_validation")
            run(["agent_order.analyze_badcases", "--run-dir", str(path / "validation200")], f"n{n}_badcases")
            traces = read(path / "validation200/traces.jsonl")
            assert [r["task"] for r in traces] == [t.to_dict() for t in old + fresh]
            report = json.loads((path / "training/report.json").read_text())
            assert report["processed_samples"] == 4000 and report["skipped_updates"] == 0
            results.append({"n": n, "old_validation": metrics(traces[:100]), "fresh_validation": metrics(traces[100:]),
                            "training": report, "expected_distinct_training_samples_seen": min(n, 4000)})
            (logs / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        w0 = read(folder / "w0/traces.jsonl")
        hist = read(folder / "historical57_fresh/traces.jsonl")
        lines = ["# 数据规模对照（2026-12-04）", "", "同一原始W0、batch4、LR3e-6、1000更新/4000样本呈现；嵌套1k/3k/10k新任务池。",
                 "新验证集在训练前固定，不复用此前验证属性组；最终测试集仅元数据用于排重，未训练/评分。", "",
                 "|训练数据池|旧验证成功/100|新验证成功/100|新验证首次定位/100|实际不同样本数|训练秒|显存MiB|",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        lines += [f"|W0|{metrics(w0[:100])['successes']}|{metrics(w0[100:])['successes']}|{metrics(w0[100:])['first_entity_correct']}|—|—|—|",
                  f"|历史57模型|57|{metrics(hist)['successes']}|{metrics(hist)['first_entity_correct']}|1000|—|—|"]
        for r in results:
            t = r["training"]
            lines.append(f"|{r['n']}|{r['old_validation']['successes']}|{r['fresh_validation']['successes']}|{r['fresh_validation']['first_entity_correct']}|{r['expected_distinct_training_samples_seen']}|{t['seconds_total']:.2f}|{t['peak_torch_allocated_mib']:.2f}|")
        lines += ["", "## 解释边界", "", "本轮测的是固定计算预算下增加独立数据来源的效果；10k组只抽到4k，不能声称已训完10k。",
                  "没有匹配epoch数。监督token量随任务采样变化，详见results.json；每组单seed，不能证明统计显著性。",
                  "全部任务仍共享模板、公开工具和业务规则，并非未见结构或真实业务泛化。新1k数据版本不是历史1k。",
                  f"检查点、数据清单、SHA、原始调用轨迹：`{folder}`；命令和日志：`{logs}`。"]
        text = "\n".join(lines) + "\n"
        (logs / "baselines.json").write_text(json.dumps({"w0_old": metrics(w0[:100]), "w0_fresh": metrics(w0[100:]), "historical57_fresh": metrics(hist)}, indent=2), encoding="utf-8")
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
