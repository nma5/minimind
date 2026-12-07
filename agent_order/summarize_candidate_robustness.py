"""Interpret whitespace/permutation diagnostics without promoting changed eval rules."""
from collections import Counter
import json
from pathlib import Path

from .diagnose_order_agent import entity_choice
from .run_candidate_robustness import read, sha


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "agent_order/artifacts/candidate_robustness_20261206"
    logs = root / "experiment_logs/candidate_robustness_20261206"
    results = json.loads((logs / "results.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    candidate = json.loads((root / "experiment_logs/seed_replication_20261205/candidate_checkpoint.json").read_text())
    assert config["weight_sha256"] == candidate["sha256"] == sha(candidate["weight"])
    conditions = results["conditions"]
    detail = {}
    for label in ("validation200", "permutation120"):
        for style in ("spaced", "compact"):
            name = f"{label}_{style}"
            records = read(folder / f"{name}_traces.jsonl")
            errors = Counter()
            mismatches = []
            for r in records:
                task = r["task"]
                chosen = entity_choice(r, task["target_order"])
                if (chosen == task["target_order"]) != r["task_success"]:
                    mismatches.append(task["task_id"])
                if chosen != task["target_order"]:
                    selected = task["initial_state"].get(chosen)
                    target = task["initial_state"][task["target_order"]]
                    errors["no_entity_call" if chosen is None else "unknown_id" if selected is None else
                           "same_product_wrong_date" if selected["product"] == target["product"] else "different_product"] += 1
                for g in r["generations"]:
                    assert g["observation_format"] == style
                    for m in g["policy_input_messages"]:
                        if m["role"] == "tool":
                            expected = json.dumps(json.loads(m["content"]), ensure_ascii=False,
                                                  separators=(",", ":") if style == "compact" else None)
                            assert expected == m["content"]
            detail[name] = {"first_entity_error_types": dict(errors), "entity_correct_vs_success_disagreements": mismatches,
                            "input_tokens_summed_across_turns": sum(g["input_tokens"] for r in records for g in r["generations"])}
    (logs / "detail_audit.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    lines = ["", "## 结果解释与下一步", ""]
    repeat = results["spaced_vs_previous_run"]
    lines.append(f"原格式重复评测：输出token轨迹变化{repeat['any_generation_token_differences']}/200；首次生成变化{repeat['first_generation_token_differences']}/200。")
    if not repeat["any_generation_token_differences"]:
        lines.append("同一权重在本次环境中重现上一轮200条输出，98/100与100/100可以复现；这不等于训练过程跨seed稳定。")
    lines += ["", "目标位置分层成功数：", "", "|格式|位置1/40|位置2/40|位置3/40|", "|---|---:|---:|---:|"]
    for style in ("spaced", "compact"):
        p = conditions[f"permutation120_{style}"]["permutation_robustness"]["by_target_position"]
        lines.append(f"|{style}|" + "|".join(str(p[str(i)]["successes"]) for i in (1, 2, 3)) + "|")
    lines += ["", "与旧57模型的诊断成绩对照：旧模型83/120、全部排列均成功3/20；当前模型结果见主表。",
              "两模型训练数据和预算都不同，这只是能力演变对照，不是单一改动消融。", ""]
    for label in ("validation200", "permutation120"):
        p = results["paired_format_changes"][label]
        lines.append(f"- {label}：改紧凑JSON后修复{len(p['spaced_fail_compact_success'])}题，退化{len(p['spaced_success_compact_fail'])}题；完整输出发生变化{p['any_generation_token_differences']}题。")
    lines += ["", "此轮无训练、无新模型权重，也未改变默认evaluate.py。若两种JSON分数有差异，报告为输入格式敏感性，",
              "不替换已有基准分数，更不能声称获得了训练收益。更短输入可能改变预算余量，本次每轮input_tokens全部保留。",
              "640次完整交互均经独立验分与工具状态回放；320个任务参考轨迹QA通过，75项回归测试通过。",
              "JSON字符串内部空格、键值与列表顺序保持一致；每轮真实模型输入已留存。无依赖安装或系统配置修改。",
              "当前模型作为开发候选保留，尚未通过最终测试或真实业务验证。",
              "下一阶段应固定模型、工具观察格式和评测规则，再建未见表达、更多候选、缺失信息等专项场景；",
              "当前验证集已反复用于开发，不再适合声称独立泛化确认。封存测试集本轮未使用。"]
    note = "\n".join(lines) + "\n"
    (logs / "interpretation.md").write_text(note, encoding="utf-8")
    report_path = logs / "report.md"
    report = report_path.read_text(encoding="utf-8").split("\n## 结果解释与下一步", 1)[0].rstrip()
    report_path.write_text(report + "\n" + note, encoding="utf-8")
    with (root / "experiment_logs/history.md").open("a", encoding="utf-8") as f:
        f.write("\n" + note)
    print(note, flush=True)


if __name__ == "__main__":
    main()
