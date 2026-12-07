"""Pre-frozen paired generalization probe: new phrasing and more distractor orders."""
from collections import Counter
import argparse
import copy
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import subprocess

from .build_sft import candidates, fingerprint, group_key, group_split
from .diagnose_order_agent import entity_choice
from .evaluate import Limits, MiniMindPolicy, run_task
from .replay import replay
from .run_candidate_robustness import read, sha, trace_summary, verify_trace
from .run_data_scale import valid_request, write
from .tasks import Task, FAMILIES, generate_tasks


def rewritten_request(task, index):
    target = task.initial_state[task.target_order]
    oid, product, day = task.target_order, target["product"], target["created_at"]
    templates = {
        "detail": [f"麻烦调出编号为{oid}的订单详情。", f"我想了解一下{oid}这笔订单的具体信息。",
                   f"订单号是{oid}，帮我查查它的详情。", f"替我看一下{oid}订单的商品、下单日期和状态。",
                   f"能把{oid}这笔订单的信息查给我吗？"],
        "shipping": [f"我买的{product}，下单时间{day}，现在物流怎么样？",
                     f"帮我跟进一下{day}订购的{product}的配送情况。",
                     f"想查一下那笔{product}的物流，是{day}下的单。",
                     f"{day}买的{product}发到哪儿了？帮我查物流。",
                     f"请看一下我的{product}订单物流，购买日期是{day}。"],
        "cancel": [f"我{day}订的{product}不想要了，麻烦取消订单。",
                   f"替我撤销那笔{product}订单，下单日期是{day}。",
                   f"我想取消{product}，是{day}购买的那一单。",
                   f"{day}下单的{product}，能帮我把订单取消吗？",
                   f"请办理取消：商品{product}，下单时间{day}。"]}
    return templates[task.intent][index % 5]


def more_candidates(parent, count):
    task = copy.deepcopy(parent)
    rng = random.Random(task.seed + 20261206)
    visible = lambda: [k for k, v in task.initial_state.items() if v["user_id"] == task.user_id]
    if count < len(visible()):
        raise ValueError("Can only add candidates")
    target = task.initial_state[task.target_order]
    target_date = date.fromisoformat(target["created_at"])
    dates = [date(2026, 1, 1) + timedelta(days=i) for i in range(365)]
    dates.sort(key=lambda d: (abs((d-target_date).days), d))
    used_dates = {v["created_at"] for v in task.initial_state.values() if v["product"] == target["product"]}
    new_count = 0
    while len(visible()) < count:
        while True:
            oid = f"O{rng.randrange(1000, 9999)}"
            if oid not in task.initial_state:
                break
        if new_count % 3 == 1:
            product, day = "绿色水杯", target["created_at"]
            assert product != target["product"]
        else:
            product = target["product"]
            day = next(d.isoformat() for d in dates if d.isoformat() not in used_dates)
            used_dates.add(day)
        new = {"user_id": task.user_id, "product": product, "created_at": day,
               "status": ("paid", "shipped", "cancelled")[new_count % 3]}
        entries = list(task.initial_state.items())
        entries.insert(rng.randrange(len(entries)+1), (oid, new))
        task.initial_state = dict(entries)
        new_count += 1
    task.task_id += f"_c{count}"
    return task


def assert_unique_target(task):
    target = task.initial_state[task.target_order]
    matches = [oid for oid, order in task.initial_state.items() if order["user_id"] == task.user_id
               and order["product"] == target["product"] and order["created_at"] == target["created_at"]]
    assert matches == [task.target_order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Resume only a matching frozen design and saved task prefix")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    result_dir = Path("agent_order/artifacts/generalization_v2_20261206")
    logs = Path("experiment_logs/generalization_v2_20261206")
    gpu = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True)
    used_memory, utilization = map(int, gpu.stdout.strip().split(","))
    if used_memory > 1000 or utilization > 10:
        raise RuntimeError("GPU0 occupied")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    result_dir.mkdir(exist_ok=args.resume)
    logs.mkdir(exist_ok=args.resume)

    def progress(text):
        with (logs / "progress.log").open("a", encoding="utf-8") as f:
            f.write(datetime.now(timezone.utc).isoformat() + " " + text + "\n")

    try:
        source = Path("agent_order/artifacts/sft_v1_20261127")
        heldout = [Task(**r) for name in ("validation", "test") for r in read(source / f"{name}_tasks.jsonl")]
        heldout += [Task(**r) for r in read("agent_order/artifacts/data_scale_20261204/fresh_validation_tasks.jsonl")]
        blocked = heldout + generate_tasks(30, 42)
        blocked_groups = {fingerprint(group_key(t)) for t in blocked}
        blocked_prompts = {t.prompt for t in blocked}
        groups, prompts, group_family_pairs, parents, used = set(), set(), set(), [], Counter()
        for attempt, task in enumerate(candidates(5000000)):
            if attempt > 100000:
                raise RuntimeError("Could not fill 30 parent tasks")
            group = fingerprint(group_key(task))
            if (group_split(task) != "validation" or not valid_request(task) or used[task.family] == 5
                    or group in blocked_groups or (group, task.family) in group_family_pairs
                    or task.prompt in blocked_prompts):
                continue
            task.task_id = f"generalization_{task.seed}_{task.family}"
            parents.append(task)
            groups.add(group)
            prompts.add(task.prompt)
            group_family_pairs.add((group, task.family))
            used[task.family] += 1
            if len(parents) == 30:
                break
        assert len(parents) == 30
        # Verify actual training-pool separation, not merely the split bucket.
        training_tasks = [Task(**r) for r in read("agent_order/artifacts/data_scale_20261204/train10000_tasks.jsonl")]
        assert not groups & {fingerprint(group_key(t)) for t in training_tasks}
        assert not {t.prompt for t in parents} & {t.prompt for t in training_tasks}
        assert not {t.seed for t in parents} & {t.seed for t in blocked + training_tasks}
        conditions = {name: [] for name in ("baseline3", "paraphrase3", "candidates6", "candidates10", "paraphrase10")}
        qa = []
        family_index = Counter()
        for parent in parents:
            index = family_index[parent.family]
            family_index[parent.family] += 1
            para = copy.deepcopy(parent)
            para.prompt = rewritten_request(parent, index)
            para.task_id += "_paraphrase"
            six, ten = more_candidates(parent, 6), more_candidates(parent, 10)
            combo = copy.deepcopy(ten)
            combo.prompt = para.prompt
            combo.task_id += "_paraphrase"
            for name, variant in zip(conditions, (parent, para, six, ten, combo)):
                assert_unique_target(variant)
                assert variant.target_order == parent.target_order and variant.intent == parent.intent
                assert variant.initial_state[variant.target_order] == parent.initial_state[parent.target_order]
                for oid, order in parent.initial_state.items():
                    assert variant.initial_state[oid] == order
                ref = replay(variant)
                assert ref["task_success"]
                conditions[name].append(variant)
                qa.append({"condition": name, "parent": parent.task_id, "reference": ref})
        write(result_dir / "reference_qa.jsonl", qa)
        manifests = {}
        for name, tasks in conditions.items():
            path = result_dir / f"{name}_tasks.jsonl"
            if path.exists():
                assert read(path) == [t.to_dict() for t in tasks], "Frozen tasks changed"
            write(path, [t.to_dict() for t in tasks])
            manifests[name] = {"tasks": len(tasks), "sha256": sha(path)}
        # Entire design and tasks persisted before the first model generation.
        weight = Path("agent_order/artifacts/seed_replication_20261205/n10000/training/order_sft_pilot_768.pth")
        weight_sha = sha(weight)
        assert weight_sha == "d2c34d05956a8f18be6841983bd421aee6e2989a77491cb6ea639434c94f2b8c"
        design = {"date": "2026-12-06", "conditions": manifests, "parents": 30, "per_family": 5,
                  "weight_sha256": weight_sha, "limits": vars(Limits()), "observation_format": "unchanged default spaced JSON",
                  "training_group_overlap": 0, "previous_heldout_group_overlap": 0, "selection_seed": 5000000,
                  "unique_parent_attribute_groups": len(groups), "unique_parent_requests": len(prompts),
                  "selection_note": "attribute group can repeat across families within this probe, at most once per family; no overlap with prior heldouts/training",
                  "no_training": True, "frozen_test_scored": False,
                  "heldout_access": "frozen test task metadata read for exclusion only",
                  "manipulation": "phrasing retains ISO date and product; counts refer to visible current-user orders; all original relative order retained",
                  "scope": "new prompts are hand-authored templates, more distractors share product or target date; tools/rules unchanged",
                  "limitations": "30 correlated parents, some share request attributes across status families, 5 per family; synthetic stress probe, not production readiness"}
        if (result_dir / "design.json").exists():
            assert json.loads((result_dir / "design.json").read_text()) == design, "Frozen design changed"
        (result_dir / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
        progress("FROZEN: all150referenceQApassed, split exclusions verified; start model evaluation")
        policy = MiniMindPolicy(weight, "cuda")
        policy.torch.manual_seed(42)
        (result_dir / "model.json").write_text(json.dumps(policy.metadata, indent=2), encoding="utf-8")
        results, all_records = {}, {}
        for name, tasks in conditions.items():
            trace_path = result_dir / f"{name}_traces.jsonl"
            records = read(trace_path) if trace_path.exists() else []
            assert [r["task"] for r in records] == [t.to_dict() for t in tasks[:len(records)]]
            assert len(records) <= len(tasks)
            for record in records:
                verify_trace(record)
            progress("START " + name)
            with trace_path.open("a", encoding="utf-8") as f:
                for index in range(len(records), len(tasks)):
                    task = tasks[index]
                    record = run_task(task, policy, Limits())
                    verify_trace(record)
                    records.append(record)
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    progress(f"{name} {index+1}/30 success={record['task_success']} {task.task_id}")
            all_records[name] = records
            summary = trace_summary(records)
            summary["maximum_input_tokens"] = max(g["input_tokens"] for r in records for g in r["generations"])
            summary["first_call_correct_among_attribute_tasks"] = sum(entity_choice(r,r["task"]["target_order"]) == r["task"]["target_order"] for r in records if r["task"]["intent"] != "detail")
            if name != "baseline3":
                base = all_records["baseline3"]
                summary["improved_over_paired_base"] = [tasks[i].task_id for i, (a,b) in enumerate(zip(base, records)) if not a["task_success"] and b["task_success"]]
                summary["regressed_vs_paired_base"] = [tasks[i].task_id for i, (a,b) in enumerate(zip(base, records)) if a["task_success"] and not b["task_success"]]
            results[name] = summary
            (logs / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        lines = ["# 未见表达与候选数泛化诊断（2026-12-06）", "", "固定第二种子10k权重与默认JSON格式，不训练。30个全新母任务，6类各5条；任务与评测设计均在生成前冻结。",
                 "候选数为当前用户可见订单数；同商品不同日期、同日期不同商品为干扰，目标仍唯一。",
                 "保留原订单相对顺序，新增候选插入列表；因此改变候选数也改变绝对位置和上下文长度。", "",
                 "|条件|完整成功/30|首次定位/30|属性定位/25|最大输入token|", "|---|---:|---:|---:|---:|"]
        for name, r in results.items():
            lines.append(f"|{name}|{r['successes']}|{r['correct_first_entity']}|{r['first_call_correct_among_attribute_tasks']}|{r['maximum_input_tokens']}|")
        lines += ["", "每组只有5条明确ID查询，可能无需读取列表；属性任务25条更能体现候选选择。",
                 f"每组30条母任务，实际{len(groups)}个请求属性组、{len(prompts)}条不同原请求；不同取消状态可共享本轮请求属性。",
                 "母任务及其变体相关，不应将150次交互当150条独立泛化样本。新表达由人工模板构造，仍非真实用户分布。",
                  "表达变化保留ISO日期；未评测自然语言日期、缺失信息或模糊请求，后者需要新的交互与评分规则。",
                  "150条任务均经参考轨迹QA，模型轨迹逐条重新验分与工具回放；没有改变预算或静默截断。",
                  "原始冻结200条测试集只读元数据排除交集，未训练或评分。新任务以后若用于调优即成为开发集。",
                  f"设计、任务、参考QA、模型输出与工具轨迹：`{result_dir}`；进度与结果：`{logs}`。"]
        text = "\n".join(lines) + "\n"
        (logs / "report.md").write_text(text, encoding="utf-8")
        with Path("experiment_logs/history.md").open("a", encoding="utf-8") as f:
            f.write("\n\n" + text)
        progress("COMPLETE")
        (logs / "completion.json").write_text(json.dumps({"status": "complete", "resume": args.resume,
            "previous_failure_retained": (logs / "failure.txt").exists()}), encoding="utf-8")
        print(text, flush=True)
    except BaseException as exc:
        (logs / "failure.txt").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
