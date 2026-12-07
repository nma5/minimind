"""Annotate the learning curve with paired full-validation changes and limitations."""
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "agent_order/artifacts/learning_curve_20261204"
    logs = root / "experiment_logs/learning_curve_20261204"
    results = json.loads((logs / "results.json").read_text())
    def rows(path):
        return [json.loads(x) for x in path.read_text().splitlines()]
    base = {r["task"]["task_id"]: r for r in rows(root / "agent_order/artifacts/sft_epoch1_server_validation100_20261128/traces.jsonl")}
    new = rows(out / "selected_validation100/traces.jsonl")
    assert len(new) == 100 and {r["task"]["task_id"] for r in new} == set(base)
    assert all(r["task"] == base[r["task"]["task_id"]]["task"] for r in new)
    counts = {r["loss"]["order_id"]["token_count"] for r in results}
    assert counts == {949}
    assert {r["loss"]["other"]["token_count"] for r in results} == {12231}
    train = json.loads((out / "training/report.json").read_text())
    assert train["skipped_updates"] == 0
    improved = [r["task"]["task_id"] for r in new if r["task_success"] and not base[r["task"]["task_id"]]["task_success"]]
    regressed = [r["task"]["task_id"] for r in new if not r["task_success"] and base[r["task"]["task_id"]]["task_success"]]
    (logs / "paired_changes.json").write_text(json.dumps({"improved": improved, "regressed": regressed}, indent=2), encoding="utf-8")
    lines = ["", "## 结论", "", "最早采样的25步点已比0步少成功3题；并非训练至300步才开始出现回退。",
             "未测1–24步，不能精确定位退化首次发生的更新。100/200步子集又部分恢复，曲线并非单调。",
             "所有续训点的分层子集均未超过起点20/30。100步在完整验证集57/100与基线持平，",
             f"但修复{len(improved)}题、退化{len(regressed)}题，并非同一组题全部保持正确。继续保留原基线，不晋级。", "",
             "参考历史条件下ID NLL从0.1763降至0.1332，但ID token准确率未提高，交互定位也下降。",
             "降低平均负对数似然可能只是提高部分正确token的置信度，不能推导ID整串选择正确率提高。",
             "其他监督token的NLL极低且teacher-forced准确率100%，说明在正确参考历史下模板/输出结构很容易，",
             "不能用这个现象证明模型具有一般业务推理能力。", "",
             "本轮还不能区分遗忘、学习率/优化器重新初始化、数据/推理分布差异与解码边界变化；",
             "下一轮优先单独测列表后的首次目标ID整串正确率、候选ID的序列打分以及日期错配，",
             "把局部ID复制与整份候选筛选区分，再决定是否做定位专项损失或改变训练样本。", "",
             f"训练未OOM、跳过更新0，峰值PyTorch分配{train['peak_torch_allocated_mib']:.2f}MiB；",
             "各检查点均经MiniMindPolicy严格重载，最终检查点另经导出重载检查。64项测试通过。",
             "6份loss统计的token数量一致（949个ID目标token、12231个其他目标token），每份均100条参考轨迹。",
             "本轮有180次完整交互子集评测和100次选点复核。测试集未使用，改动尚未提交。"]
    appendix = "\n".join(lines) + "\n"
    for path in (logs / "report.md", root / "experiment_logs/history.md"):
        with path.open("a", encoding="utf-8") as f:
            f.write(appendix)
    print(appendix)


if __name__ == "__main__":
    main()
