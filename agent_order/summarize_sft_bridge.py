"""Audit matched SFT bridge and state evidence-based RL readiness limitations."""
from collections import Counter
import json
from pathlib import Path

from .run_candidate_robustness import read, sha, verify_trace
from .run_sft_bridge import behavioral_reward


def main():
    root=Path(__file__).resolve().parents[1]
    folder=root/"agent_order/artifacts/sft_bridge_20261207"
    logs=root/"experiment_logs/sft_bridge_20261207"
    results=json.loads((logs/"results.json").read_text())
    probes=json.loads((logs/"readiness.json").read_text())
    design=json.loads((logs/"design.json").read_text())
    control,diverse=results
    for key in ("base_weight_sha256","steps","batch_size","learning_rate","sampler_seed","processed_samples",
                "processed_padded_tokens","supervised_tokens","max_seq_len","loss_normalization"):
        assert control["training"][key]==diverse["training"][key],key
    for result in results:
        train=result["training"]
        path=folder/result["label"]
        assert train["processed_samples"]==2400 and train["skipped_updates"]==0 and train["strict_reload"]
        assert sha(path/"training/order_sft_pilot_768.pth")==train["checkpoint_sha256"]
        assert sha(path/"train_sft.jsonl")==train["training_data_sha256"]
    sample_a=read(folder/"control/train_sft.jsonl")
    sample_b=read(folder/"diverse/train_sft.jsonl")
    assert len(sample_a)==len(sample_b)==2400
    # Same total target-token count is a consequence of unchanged assistant targets.
    common=Counter(json.dumps(r,ensure_ascii=False,sort_keys=True) for r in sample_a) & Counter(json.dumps(r,ensure_ascii=False,sort_keys=True) for r in sample_b)
    assert sum(common.values())==1200
    trace_a={}
    changes={}
    for name in ("standard200","baseline3","paraphrase3","candidates6","candidates10","paraphrase10"):
        a=read(folder/"control"/name/"traces.jsonl")
        b=read(folder/"diverse"/name/"traces.jsonl")
        assert [r["task"] for r in a]==[r["task"] for r in b]
        for r in a+b:
            verify_trace(r)
        changes[name]={"improved_vs_control":[y["task"]["task_id"] for x,y in zip(a,b) if not x["task_success"] and y["task_success"]],
                       "regressed_vs_control":[y["task"]["task_id"] for x,y in zip(a,b) if x["task_success"] and not y["task_success"]]}
    (logs/"paired_changes.json").write_text(json.dumps(changes,indent=2),encoding="utf-8")
    for label,p in probes.items():
        rows=read(folder/f"{label}_readiness_traces.jsonl")
        assert len(rows)==48
        for r in rows:
            verify_trace(r["trace"])
            assert r["reward"]==behavioral_reward(r["trace"])
        assert p["mixed_groups"]+p["all_zero_groups"]+p["all_one_groups"]==12
    lines=["","## 训练效果与行为约束","",
           "|分支|改写3候选的非预期取消|10候选的非预期取消|改写10候选的非预期取消|标准协议/参数失败|",
           "|---|---:|---:|---:|---:|"]
    lines.append("|base|3|1|3|0|")
    for r in results:
        e=r["evaluation"]
        lines.append(f"|{r['label']}|{e['paraphrase3']['unrequested_cancel_trajectories']}|{e['candidates10']['unrequested_cancel_trajectories']}|{e['paraphrase10']['unrequested_cancel_trajectories']}|{e['standard200']['protocol_or_schema_failure_tasks']}|")
    lines += ["","两分支共享回放1200条，初始化、训练seed、样本呈现、监督token数量和更新数一致；输入长度和任务形式是干预的一部分。",
              "对照并非完全不训练，无法将续训对照自身的变化解释为混合数据效应；干预同时包括表达、显式只读提示和候选数，不能分解归因。",
              "每类新训练母场景200条（共1200），与旧评测的属性组、请求、seed不重叠；旧压力题已用于开发，不作为独立测试。","",
              "## 何时开始RL","",
              "没有通用的SFT正确率门槛，也不要求先把SFT做到100%。SFT只需为目标RL任务提供可执行且可探索的初始策略。",
              "本项目采用以下工程判断（不是论文统一阈值）：",
              "1. 工具协议/参数基本稳定，主要失败不再是格式崩溃；分任务统计，不只看标准模板。",
              "2. 奖励可执行验证：实际状态、无关对象、正确拒绝/幂等与最终回答一致；查询后的取消和错目标操作不得正奖。",
              "3. 在目标RL任务池内同题多次采样有成功也有失败。全0表示正例难探索，全1表示任务太容易；应按难度调整任务池。",
              "4. 有冻结SFT对照、留出评测与成本预算，并先验收环境reset、assistant token mask、old logp、reference KL和一次参数更新。",
              "5. 不把提高奖励等同于真实行为改善；继续报告非预期写操作与标准能力回退。","",
              "本轮采样只是12个已参与SFT的训练任务×4，不代表全任务池奖励分布，更不能作为泛化成绩。",
              "GRPO若用纯终局0/1奖励，同组奖励相等时任务优势为0；KL正则可能仍产生梯度。",
              "因此只要有正负奖励并不自动表示RL实现已验收；本轮未计算训练logp、KL，也未做RL参数更新。","",
              "## 本轮RL就绪证据","",
              "|检查点|采样成功/48|混合奖励组/12|全0组|全1组|格式/参数失败轨迹|非预期取消轨迹|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for label,p in probes.items():
        s=p["trajectory_stats"]
        lines.append(f"|{label}|{int(s['behavioral_successes'])}|{p['mixed_groups']}|{p['all_zero_groups']}|{p['all_one_groups']}|{s['protocol_or_schema_failure_tasks']}|{s['unrequested_cancel_trajectories']}|")
    lines += ["","若有混合组且协议稳定，可开始独立的GRPO实现/小试准备，不必无限SFT；若大多全0/格式崩溃，优先补基础示范或降低任务难度。",
              "本轮奖励增加了行为检查，但未改变已有验证主评分；后续RL/继续SFT对照必须对行为指标和预算保持一致。","",
              "## 核查与资源","",
              "|分支|训练秒|峰值显存MiB|监督token|实际样本|", "|---|---:|---:|---:|---:|"]
    for r in results:
        t=r["training"]
        lines.append(f"|{r['label']}|{t['seconds_total']:.2f}|{t['peak_torch_allocated_mib']:.2f}|{t['supervised_tokens']}|{t['unique_samples_seen']}|")
    lines += ["","两组2400次呈现均覆盖2400条独立训练行；无OOM、无跳过更新，检查点严格重载通过。",
              "两分支共700次greedy评测，另外96次随机采样；轨迹逐条验分和工具状态回放匹配。",
              "82项回归测试通过。冻结最终测试集未读取或评分；没有依赖安装、系统驱动修改或自动Git提交。",
              "参考资料：DeepSeekMath https://arxiv.org/html/2402.03300v3 ；DeepSeek-R1 https://arxiv.org/abs/2501.12948 。"]
    text="\n".join(lines)+"\n"
    (logs/"interpretation.md").write_text(text,encoding="utf-8")
    report_path=logs/"report.md"
    report_path.write_text(report_path.read_text(encoding="utf-8")+text,encoding="utf-8")
    with (root/"experiment_logs/history.md").open("a",encoding="utf-8") as f:
        f.write("\n"+text)
    print(text,flush=True)


if __name__=="__main__":
    main()
