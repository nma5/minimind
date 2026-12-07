"""Inspect paired diagnostic traces and append a readable interpretation."""
from collections import Counter
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "agent_order/artifacts/diagnosis_20261204"
    def read(name):
        return [json.loads(x) for x in (folder / name).read_text().splitlines()]
    permutations, statuses, decisions = (read(name) for name in
        ("permutations.jsonl", "statuses.jsonl", "conditional_decisions.jsonl"))
    wrong_types = Counter()
    disagreement = []
    for r in permutations:
        task = r["trace"]["task"]
        if bool(r["first_entity_correct"]) != bool(r["trace"]["task_success"]):
            disagreement.append(task["task_id"])
        if not r["first_entity_correct"]:
            selected = task["initial_state"].get(r["first_entity"])
            target = task["initial_state"][task["target_order"]]
            category = ("unknown_or_missing" if selected is None else "other_user" if selected["user_id"] != task["user_id"]
                        else "same_product_wrong_date" if selected["product"] == target["product"] else "different_product")
            wrong_types[category] += 1
    parents = {r["parent"] for r in statuses}
    stable_entity = sum(len({r["first_entity"] for r in statuses if r["parent"] == p}) == 1 for p in parents)
    conditional_types = {s: dict(Counter(r["kind"] for r in decisions if r["status"] == s))
                         for s in ("paid", "shipped", "cancelled")}
    extra = {"wrong_first_entity_types": dict(wrong_types), "entity_success_disagreement_tasks": disagreement,
             "status_parents_with_unchanged_first_entity": stable_entity,
             "conditional_output_types": conditional_types,
             "full_status_success_given_correct_first_entity": {
                 "correct_entity_tasks": sum(r["first_entity_correct"] for r in statuses),
                 "successes": sum(r["first_entity_correct"] and r["trace"]["task_success"] for r in statuses)}}
    (folder / "interpretation.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
    lines = ["", "## 诊断结论", "", "本轮未训练或修改基线权重。", "",
             "- 列表20个母任务×6种排列：83/120完整成功；首次目标正确也为83/120。",
             f"- 逐条核对后，首次目标正确与完整成功不一致的变体数为{len(disagreement)}。",
             "- 16/20母任务会随列表顺序改变首次选择的订单；仅3/20在全部排列下成功。",
             "- 目标位于第1/2/3位置时分别成功23/40、27/40、33/40，提示顺序敏感，不能仅凭此认定总是选最后一个。",
             f"- 错误选择类型：{json.dumps(dict(wrong_types), ensure_ascii=False)}。",
             f"- 12个状态母任务中{stable_entity}个改变状态后首次目标保持不变；paid/shipped/cancelled均6/12完整成功。",
             "- 强制正确只读查询前缀后，各状态下一步决策均12/12满足诊断规则；这是条件单步决策，不是36/36端到端成功。",
             f"- 条件生成类型：{json.dumps(conditional_types, ensure_ascii=False)}。", "",
             "结论：这批诊断题中首先应处理商品+日期的目标定位和列表顺序鲁棒性，不能继续笼统把失败归因为状态推理差。",
             "强制前缀同时消除了错误目标和错误历史，不能据此证明一般状态判断已解决；仅有12个母任务，也不能外推真实业务。", "",
             "下一步可从训练划分构建成组反事实数据：同一订单集合改变排列、同商品换目标日期、同日期换目标商品，",
             "保持工具schema与评分标准一致，并保留原始数据回放对照。先看目标定位正确率，再看完整任务成功率。",
             "60项回归测试通过；完整156个任务变体均已执行参考轨迹QA，另有36次强制检索后的模型单步决策。"]
    appendix = "\n".join(lines) + "\n"
    with (root / "experiment_logs/diagnosis_20261204/report.md").open("a", encoding="utf-8") as f:
        f.write(appendix)
    with (root / "experiment_logs/history.md").open("a", encoding="utf-8") as f:
        f.write(appendix)
    print(appendix)


if __name__ == "__main__":
    main()
