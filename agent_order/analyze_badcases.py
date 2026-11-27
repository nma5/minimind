"""Analyze recorded baseline traces without rerunning or relaxing evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics

from .environment import validate_call


def analyze(records):
    examples, diagnostic_counts = [], Counter()
    for record in records:
        for generation in record["generations"]:
            text = generation["text"]
            blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
            diagnostic_counts["generation_rounds"] += 1
            if blocks:
                diagnostic_counts["rounds_with_closed_tool_tags"] += 1
                remainder = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
                if remainder:
                    diagnostic_counts["rounds_with_extra_text_around_calls"] += 1
            for block in blocks:
                try:
                    call = json.loads(block)
                    diagnostic_counts["parseable_json_call_blocks"] += 1
                    if validate_call(call) is None:
                        diagnostic_counts["schema_valid_call_blocks"] += 1
                    else:
                        diagnostic_counts["invalid_call_blocks"] += 1
                except (json.JSONDecodeError, TypeError):
                    diagnostic_counts["invalid_json_call_blocks"] += 1
        if not record["task_success"] and len(examples) < 6:
            turn = record["first_error"]["turn"] if record["first_error"] else 0
            failing = next((g["text"] for g in record["generations"] if g["turn"] == turn), "")
            examples.append({"task_id": record["task"]["task_id"], "family": record["task"]["family"],
                "prompt": record["task"]["prompt"], "first_error": record["first_error"],
                "first_output": record["generations"][0]["text"] if record["generations"] else "",
                "error_turn_output": failing,
                "executed_calls": len(record["events"])})
    return {"tasks": len(records), "successes": sum(r["task_success"] for r in records),
        "termination_counts": dict(Counter(r["termination_reason"] for r in records)),
        "first_error_counts": dict(Counter(r["first_error"]["type"] for r in records if r["first_error"])),
        "executed_calls": sum(len(r["events"]) for r in records),
        "total_new_tokens": sum(r["new_tokens"] for r in records),
        "median_task_seconds": statistics.median(r["elapsed_seconds"] for r in records),
        "sum_task_seconds": sum(r["elapsed_seconds"] for r in records),
        "output_diagnostics_not_success_metrics": dict(diagnostic_counts), "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for line in (args.run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if not records:
        parser.error("No trace records")
    analysis = analyze(records)
    (args.run_dir / "badcase_analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    run = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    lines = ["# MiniMind 订单 Agent：首轮真实开发基线", "",
        "本报告使用真实权重生成；任务是开发样例，尚非冻结测试集。", "",
        f"- 任务：{analysis['tasks']}；成功：{analysis['successes']}。",
        f"- 实际执行工具次数：{analysis['executed_calls']}。",
        f"- 新生成 token 合计：{analysis['total_new_tokens']}。",
        f"- 单任务耗时中位数：{analysis['median_task_seconds']:.3f} 秒。",
        f"- 任务耗时合计：{analysis['sum_task_seconds']:.3f} 秒（含首次运行，无单独warmup，非纯decode性能）。",
        f"- PyTorch峰值已分配显存：{summary['peak_cuda_allocated_bytes'] / 1024**2:.2f} MiB（不是GPU总占用）。",
        f"- 权重SHA256：`{run['model']['weight_sha256']}`。",
        "- 权重由用户提供；已检查结构、参数键和共享权重一致性，未独立认证下载来源。", "",
        "## 错误统计", "", "```json", json.dumps(analysis["first_error_counts"], ensure_ascii=False, indent=2), "```", "",
        "## 输出诊断（不改变成功判定）", "", "```json",
        json.dumps(analysis["output_diagnostics_not_success_metrics"], ensure_ascii=False, indent=2), "```", "",
        "这些计数只检查原始输出中的调用片段；没有执行被协议拒绝的调用，也不能据此推断完整任务能力。", "",
        "## 代表轨迹", ""]
    for example in analysis["examples"]:
        lines.extend([f"### {example['task_id']} / {example['family']}", "", example["prompt"], "",
            "错误：`" + example["first_error"]["type"] + f"`，发生于第 {example['first_error']['turn']} 次生成。", "",
            "首次输出：", "", "```text", example["first_output"], "```", "",
            "错误所在轮输出：", "", "```text", example["error_turn_output"], "```", ""])
    lines.extend(["## 下一步", "",
        "先构建领域SFT示范，覆盖工具调用格式和结构化最终结果，确认token长度与监督掩码；",
        "保持本轮严格评测条件，并单独记录可解析调用比例，区分协议适配与任务决策的变化。",
        "若增加容错解析，作为独立评测配置报告，不能覆盖本轮基线；当前证据不足以判断RL收益。", ""])
    (args.run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: v for k, v in analysis.items() if k != "examples"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
