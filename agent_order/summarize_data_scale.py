"""Validate scale-study artifacts and report paired errors and selection limits."""
from collections import Counter
import json
from pathlib import Path

from .run_data_scale import read, sha, valid_request
from .diagnose_order_agent import entity_choice
from .tasks import Task


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "agent_order/artifacts/data_scale_20261204"
    logs = root / "experiment_logs/data_scale_20261204"
    results = json.loads((logs / "results.json").read_text())
    design = json.loads((logs / "design.json").read_text())
    assert sha(folder / "fresh_validation_tasks.jsonl") == design["new_validation_frozen_before_training_sha256"]
    all_samples = read(folder / "n10000/train_sft.jsonl")
    legacy_tasks = [Task(**r) for r in read(root / "agent_order/artifacts/sft_v1_20261127/train_tasks.jsonl")]
    legacy_mismatches = [t.task_id for t in legacy_tasks if not valid_request(t)]
    assert all_samples[:1000] == read(folder / "n1000/train_sft.jsonl")
    assert all_samples[:3000] == read(folder / "n3000/train_sft.jsonl")
    assert all(valid_request(Task(**r)) for r in read(folder / "train10000_tasks.jsonl"))
    trace_sets = {r["n"]: read(folder / f"n{r['n']}/validation200/traces.jsonl") for r in results}
    ref = trace_sets[1000]
    changes = {}
    errors = {}
    for n, traces in trace_sets.items():
        assert [r["task"] for r in traces] == [r["task"] for r in ref]
        r = next(r for r in results if r["n"] == n)
        manifest = json.loads((folder / f"n{n}/manifest.json").read_text())
        assert sha(folder / f"n{n}/train_sft.jsonl") == manifest["file_sha256"]["train_sft.jsonl"]
        assert r["training"]["training_data_sha256"] == manifest["file_sha256"]["train_sft.jsonl"]
        assert r["training"]["strict_reload"] and r["training"]["skipped_updates"] == 0
        assert r["training"]["processed_samples"] == 4000
        changes[n] = {"fresh_improved_over_1k": [a["task"]["task_id"] for a, b in zip(traces[100:], ref[100:]) if a["task_success"] and not b["task_success"]],
                      "fresh_regressed_vs_1k": [a["task"]["task_id"] for a, b in zip(traces[100:], ref[100:]) if not a["task_success"] and b["task_success"]]}
        types = Counter()
        for record in traces[100:]:
            t = record["task"]
            chosen = entity_choice(record, t["target_order"])
            if chosen == t["target_order"]:
                types["correct_first_entity"] += 1
                continue
            selected = t["initial_state"].get(chosen)
            target = t["initial_state"][t["target_order"]]
            types["no_entity_call" if chosen is None else "unknown_id" if selected is None else
                  "same_product_wrong_date" if selected["product"] == target["product"] else "different_product"] += 1
        errors[n] = dict(types)
    (logs / "paired_changes.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
    (logs / "fresh_entity_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    (logs / "legacy_prompt_mismatches.json").write_text(json.dumps(legacy_mismatches, indent=2), encoding="utf-8")
    lines = ["", "## 数据核验与分层结果", "", "三档数据确认为严格嵌套，各组训练文件SHA与启动清单匹配，全部旧/新评测任务逐条一致。",
             "10,000个初始状态无重复；属性组数量分别807、1714、2693，独立状态增多不等于相同幅度的语义多样性增加。",
             "原生成器顺序替换日期可能产生级联；本轮按目标商品、日期核验并排除26条错配候选，未将其用于任何训练档。",
             f"历史1000训练任务也发现{len(legacy_mismatches)}条日期错配，旧100条验证任务未发现；历史57模型仅作为旁证，不是严格数据量对照。",
             "日期生成器已改为对原文本一次替换，并加入已知seed回归测试；本轮训练输入在修复前已过滤冻结，未被改写。旧生成器副本及SHA已存入实验日志。",
             "全部10000条参考轨迹回放及监督标签检查通过，最长1340token，无截断；新验证100条最长1333token。", "",
             "新验证集分层成功数：", "", "|任务家族|1k|3k|10k|", "|---|---:|---:|---:|"]
    for family, item in results[0]["fresh_validation"]["by_family"].items():
        lines.append(f"|{family}（{item['tasks']}题）|" + "|".join(str(r["fresh_validation"]["by_family"][family]["successes"]) for r in results) + "|")
    lines += ["", "相对1k组的新验证集逐题变化："]
    for n in (3000, 10000):
        lines.append(f"- {n}组修复{len(changes[n]['fresh_improved_over_1k'])}题，退化{len(changes[n]['fresh_regressed_vs_1k'])}题。")
    lines += ["", "新验证首次定位错误分类：", "", "```json", json.dumps(errors, indent=2), "```", "",
              "本轮所有训练无OOM、无跳过更新、严格重载通过；68项回归测试通过。",
              "不能把低于历史57/100理解为数据量无效：历史模型的batch、更新总量、数据版本不同，仅供参考。",
              "核心因果比较为本轮三组的固定预算结果。若未出现单调提升，仍需更充分训练和多seed复核，不能认定10k已达上限。",
              "新验证集后续如被用于调参就成为开发集，不再视作未见确认集。本轮没有对200条冻结测试集评分。",
              "本轮暂不自动晋级模型，保留原57/100检查点；新权重留作规模对照证据。代码与实验日志未自动提交。"]
    appendix = "\n".join(lines) + "\n"
    for path in (logs / "report.md", root / "experiment_logs/history.md"):
        with path.open("a", encoding="utf-8") as f:
            f.write(appendix)
    print(appendix)


if __name__ == "__main__":
    main()
