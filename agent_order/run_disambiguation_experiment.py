"""Compare original replay with grouped order/date/permutation counterfactual SFT."""
import copy
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from .build_sft import candidates, export_sample, fingerprint, group_key, group_split, validate_tokens
from .diagnose_order_agent import permuted_tasks, entity_choice
from .tasks import Task


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]


def write_rows(path, data):
    Path(path).write_bytes(("\n".join(json.dumps(r, ensure_ascii=False) for r in data) + "\n").encode("utf-8"))


def grouped_examples(parent):
    """Same complete database, two same-product targets at different dates, all six orders."""
    target = parent.initial_state[parent.target_order]
    targets = [oid for oid, order in parent.initial_state.items()
               if order["user_id"] == parent.user_id and order["product"] == target["product"]]
    assert len(targets) == 2
    for oid in targets:
        task = copy.deepcopy(parent)
        task.target_order = oid
        order = task.initial_state[oid]
        verb = "查询物流" if task.intent == "shipping" else "取消"
        task.prompt = f"请{verb}我在{order['created_at']}下单的{order['product']}订单。"
        task.family = "shipping_by_attributes" if task.intent == "shipping" else {
            "paid": "cancel_by_attributes", "shipped": "reject_shipped", "cancelled": "already_cancelled"}[order["status"]]
        task.query_timeouts = {}
        task.task_id = f"counterfactual_{parent.seed}_{oid}"
        for variant, position in permuted_tasks(task):
            yield variant, position


def main():
    import datasets  # noqa: F401
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    logs = Path("experiment_logs/disambiguation_20261204")
    logs.mkdir(parents=True, exist_ok=False)
    data = Path("agent_order/artifacts/sft_v1_20261127")
    artifact = Path("agent_order/artifacts/disambiguation_20261204")
    artifact.mkdir(exist_ok=False)

    def run(args, label):
        cmd = [sys.executable, "-u", "-m", *args]
        with (logs / "commands.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "label": label, "command": cmd,
                                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
        with (logs / f"{label}.log").open("w", encoding="utf-8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)

    try:
        heldout = [Task(**r) for s in ("validation", "test") for r in rows(data / f"{s}_tasks.jsonl")]
        original_tasks = [Task(**r) for r in rows(data / "train_tasks.jsonl")]
        blocked_groups = {fingerprint(group_key(t)) for t in heldout + original_tasks}
        heldout_prompts = {t.prompt for t in heldout}
        groups, chosen, used = set(), [], Counter()
        for attempt, parent in enumerate(candidates(800000)):
            if attempt > 100000:
                raise RuntimeError("Could not fill groups")
            if parent.family not in ("shipping_by_attributes", "cancel_by_attributes") or used[parent.intent] == 25:
                continue
            variants = list(grouped_examples(parent))
            keys = {fingerprint(group_key(t)) for t, _ in variants}
            if (keys & (blocked_groups | groups) or any(group_split(t) != "train" or t.prompt in heldout_prompts for t, _ in variants)):
                continue
            groups.update(keys)
            used[parent.intent] += 1
            chosen.extend(variants)
            if len(chosen) == 600:
                break
        assert len(chosen) == 600
        assert not ({t.seed for t, _ in chosen} & {t.seed for t in heldout})
        # export_sample executes every plan and independently verifies its state and final result.
        exported = [export_sample(t) for t, _ in chosen]
        counterfactuals = [s for s, _ in exported]
        tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
        stats = validate_tokens(counterfactuals, tokenizer, 1536)
        write_rows(artifact / "grouped_sft.jsonl", counterfactuals)
        write_rows(artifact / "grouped_tasks.jsonl", [t.to_dict() for t, _ in chosen])
        write_rows(artifact / "grouped_references.jsonl", [r for _, r in exported])
        audit = {"scenes": 50, "samples": 600, "groups_per_scene": "2 requests x 6 list permutations",
                 "families": dict(Counter(t.family for t, _ in chosen)), "target_positions": dict(Counter(p for _, p in chosen)),
                 "token_audit": stats, "heldout_group_overlap": 0, "heldout_prompt_overlap": 0,
                 "heldout_seed_overlap": 0, "original_group_overlap": 0,
                 "test_access": "task metadata only for exclusion; no test reference answers or test scoring"}
        (artifact / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        # Reuse exactly the original 1200-presentation control, not an incomparable earlier LR run.
        original = rows(data / "train_sft.jsonl")
        control_pool = Path("agent_order/artifacts/mixture_t0_20261204")
        control_manifest = json.loads((control_pool / "manifest.json").read_text())
        control_data = rows(control_pool / "train_sft.jsonl")
        assert len(control_data) == 1200
        assert hashlib.sha256((control_pool / "train_sft.jsonl").read_bytes()).hexdigest() == control_manifest["file_sha256"]["train_sft.jsonl"]
        # Match the control's final shuffle and retain the same first 600 source examples.
        selection = [("original", i) for i in range(1200)]
        random.Random(20261206).shuffle(selection)
        inverse = {index: control_data[position] for position, (_, index) in enumerate(selection)}
        combined = [inverse[i] for i in range(600)] + counterfactuals
        random.Random(20261206).shuffle(combined)
        training = artifact / "train_sft.jsonl"
        write_rows(training, combined)
        from dataset.lm_dataset import SFTDataset
        formatter = SFTDataset.__new__(SFTDataset)
        formatter.tokenizer = tokenizer
        maximum = max(len(tokenizer(formatter.create_chat_prompt(r["conversations"])).input_ids) for r in combined)
        assert maximum <= 1536
        manifest = {"file_sha256": {training.name: hashlib.sha256(training.read_bytes()).hexdigest()},
                    "splits": {"train": {"max_tokens": maximum}}, "presentations": 1200,
                    "original_presentations": 600, "grouped_presentations": 600,
                    "limitation": "matched sample/update budgets; token counts and source diversity differ"}
        (artifact / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        base = "agent_order/artifacts/sft_epoch1_server_20261128/order_sft_pilot_768.pth"
        base_sha = "6e09b97ae6bfb3e36a550d4c0e62b44d19d1f56ef7874fd7799adebef92eee88"
        run(["agent_order.sft_pilot", "--weight", base, "--expected-weight-sha256", base_sha,
             "--data", str(training), "--manifest", str(artifact / "manifest.json"),
             "--output-dir", str(artifact / "training"), "--batch-size", "4", "--steps", "300",
             "--sample-count", "1200", "--learning-rate", "1e-6", "--max-seq-len", "1536",
             "--seed", "20261204", "--log-interval", "50"], "grouped_train")
        run(["agent_order.evaluate", "--weight", str(artifact / "training/order_sft_pilot_768.pth"),
             "--tasks-file", str(data / "validation_tasks.jsonl"), "--count", "100",
             "--output-dir", str(artifact / "validation100"), "--device", "cuda"], "grouped_validation")
        run(["agent_order.analyze_badcases", "--run-dir", str(artifact / "validation100")], "grouped_badcases")
        diagnosis = rows("agent_order/artifacts/diagnosis_20261204/permutations.jsonl")
        diag_file = artifact / "diagnostic_tasks.jsonl"
        write_rows(diag_file, [r["trace"]["task"] for r in diagnosis])
        for label, weight in (("control", str(control_pool / "training/order_sft_pilot_768.pth")),
                              ("grouped", str(artifact / "training/order_sft_pilot_768.pth"))):
            run(["agent_order.evaluate", "--weight", weight, "--tasks-file", str(diag_file), "--count", "120",
                 "--output-dir", str(artifact / f"{label}_permutation120"), "--device", "cuda"], f"{label}_permutation")
        results = []
        for label, trace_data, validation, train in (
            ("base", [r["trace"] for r in diagnosis], rows("agent_order/artifacts/sft_epoch1_server_validation100_20261128/traces.jsonl"), None),
            ("original_control", rows(artifact / "control_permutation120/traces.jsonl"), rows(control_pool / "validation100/traces.jsonl"), json.loads((control_pool / "training/report.json").read_text())),
            ("grouped_50pct", rows(artifact / "grouped_permutation120/traces.jsonl"), rows(artifact / "validation100/traces.jsonl"), json.loads((artifact / "training/report.json").read_text()))):
            by_id = {r["task"]["task_id"]: r for r in trace_data}
            assert all(by_id[r["trace"]["task"]["task_id"]]["task"] == r["trace"]["task"] for r in diagnosis)
            parent_groups = {}
            for r in diagnosis:
                actual = by_id[r["trace"]["task"]["task_id"]]
                parent_groups.setdefault(r["parent"], []).append(actual)
            results.append({"label": label, "validation_successes": sum(r["task_success"] for r in validation),
                            "permutation_successes": sum(r["task_success"] for r in trace_data),
                            "correct_first_entity": sum(entity_choice(r, r["task"]["target_order"]) == r["task"]["target_order"] for r in trace_data),
                            "parents_all_success": sum(all(r["task_success"] for r in rs) for rs in parent_groups.values()),
                            "parents_choice_changed": sum(len({entity_choice(r, r["task"]["target_order"]) for r in rs}) > 1 for rs in parent_groups.values()),
                            "train": train})
        (logs / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        lines = ["# 成组消歧数据实验（2026-12-04）", "", "共同57/100起点，batch4，LR1e-6，300次更新，1200条样本呈现。",
                 "原始对照精确复用mixture_t0_20261204，权重/样本/配置均留存；只新增50%成组数据分支。",
                 "成组分支600条来自50个新场景，每场景两种目标日期×6种列表顺序；再混合600条原数据回放。", "",
                 "|模型|原验证集/100|排列诊断/120|首次定位正确/120|全部排列成功母题/20|选择随排列改变母题/20|",
                 "|---|---:|---:|---:|---:|---:|"]
        for r in results:
            lines.append(f"|{r['label']}|{r['validation_successes']}|{r['permutation_successes']}|{r['correct_first_entity']}|{r['parents_all_success']}|{r['parents_choice_changed']}|")
        lines += ["", "预算按样本/更新匹配，监督token数和场景多样性不同；单seed、固定学习率、优化器重新初始化。",
                  "排列诊断已用于发现问题，是开发指标；同母题变体有关联，不是独立测试成绩。未使用冻结测试集评分。",
                  f"数据审计、权重、训练日志、原始工具轨迹均保存在 `{artifact}`。"]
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
