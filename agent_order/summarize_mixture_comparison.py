"""Add paired case changes and checkpoint-selection decision to the mixture report."""
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "experiment_logs/mixture_comparison_20261204"
    results = json.loads((folder / "results.json").read_text())
    def traces(path):
        return {r["task"]["task_id"]: r for r in
                [json.loads(x) for x in path.read_text().splitlines()]}
    base = traces(root / "agent_order/artifacts/sft_epoch1_server_validation100_20261128/traces.jsonl")
    transitions = []
    for r in results:
        rows = traces(root / r["path"] / "validation100/traces.jsonl")
        assert set(rows) == set(base)
        assert all(rows[k]["task"] == base[k]["task"] for k in rows)
        assert r["train"]["processed_samples"] == 1200
        assert r["train"]["skipped_updates"] == 0
        improved = [k for k in rows if rows[k]["task_success"] and not base[k]["task_success"]]
        regressed = [k for k in rows if base[k]["task_success"] and not rows[k]["task_success"]]
        transitions.append({"targeted_percent": r["targeted_percent"], "improved": improved,
                            "regressed": regressed})
    (folder / "paired_changes.json").write_text(json.dumps(transitions, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["", "## 结论与检查点选择", "", "三组均未超过57/100的共同起点，本轮不晋级权重。25%组比本轮原始续训组多成功2题，",
             "但仍比起点少3题；单次100题结果不足以证明混合比例的稳定收益。", "",
             "|任务家族|起点|0%定向|25%定向|50%定向|", "|---|---:|---:|---:|---:|"]
    original = json.loads((root / "agent_order/artifacts/sft_epoch1_server_validation100_20261128/summary.json").read_text())
    for family, counts in original["by_family"].items():
        values = [str(r["evaluation"]["by_family"][family]["successes"]) for r in results]
        lines.append(f"|{family}（共{counts['tasks']}题）|{counts['successes']}|" + "|".join(values) + "|")
    lines += ["", "相对起点的逐题变化（详见paired_changes.json）："]
    for t in transitions:
        lines.append(f"- 定向{t['targeted_percent']}%：修复{len(t['improved'])}题，同时退化{len(t['regressed'])}题。")
    lines += ["", "质量核查：300条定向轨迹全部重新执行并与旧文件逐条匹配，标签和完整答案检查通过，",
              "最长1340token，低于1536；与验证/测试任务属性组、请求、状态、seed均无交集，",
              "与原始训练集无完全重复样本。读取测试元数据仅用于排除泄漏，未使用测试参考答案训练或评分。",
              "训练均未OOM，跳过更新数0，权重严格重载通过，57项回归测试通过。",
              "本轮有序抽样预算固定1200条呈现（包含重复），不是新增1200条独立数据。",
              "监督token数不同，不能宣称严格token预算匹配；当前优化器为新建AdamW，未恢复起点优化器状态。", "",
              "下一步建议停止盲目续训，先对同一用户请求/列表顺序/状态变体做诊断，区分目标提取错误与状态决策错误，",
              "再设计反事实成组数据和原数据回放对照。当前结果没有证明遗忘是唯一原因，也不能证明SFT已经到上限。"]
    appendix = "\n".join(lines) + "\n"
    with (folder / "report.md").open("a", encoding="utf-8") as f:
        f.write(appendix)
    with (root / "experiment_logs/history.md").open("a", encoding="utf-8") as f:
        f.write(appendix)
    print(appendix)


if __name__ == "__main__":
    main()
