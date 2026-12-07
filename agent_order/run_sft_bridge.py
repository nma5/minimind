"""SFT bridge to RL: matched replay vs expression/candidate diversity, then reward-signal audit."""
from collections import Counter
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from .build_sft import candidates, group_split, export_sample, validate_tokens, fingerprint, group_key, state_key
from .tasks import Task, FAMILIES
from .run_candidate_robustness import read, sha, verify_trace
from .run_generalization_probe import more_candidates, assert_unique_target
from .evaluate import MiniMindPolicy, Limits, BudgetExceeded, run_task
from .protocol import parse_response, ProtocolError


def bridge_prompt(task, index):
    """Training expressions are different from the five diagnostic paraphrases."""
    order = task.initial_state[task.target_order]
    oid, day, product = task.target_order, order["created_at"], order["product"]
    options = {
        "detail": [f"只查询，不要取消。需要查看订单{oid}的完整详情。", f"请读取订单{oid}的资料，返回商品、日期、状态。",
                   f"我要查单：{oid}。这次仅了解订单详情，不办理取消。", f"帮忙查询{oid}订单的信息即可，不做任何修改。"],
        "shipping": [f"仅查配送进度：{day}购买的{product}，不用取消。", f"我需要{day}那笔{product}订单的物流信息。",
                     f"商品是{product}，日期{day}，这次想了解配送状态。", f"请追踪{product}的物流，限定下单日{day}。"],
        "cancel": [f"请取消下单日为{day}的{product}，不要操作其他日期的订单。", f"办理撤单，商品{product}，购买日{day}。",
                   f"需要停止这笔交易：{day}的{product}订单，请帮忙取消。", f"我决定取消{day}订购的{product}，请按订单状态处理。"]}
    return options[task.intent][index % 4]


def behavioral_reward(record):
    """Executable terminal reward; read-only intent cannot earn credit after a cancel call."""
    task = record["task"]
    forbidden = [e for e in record["events"] if e["call"]["name"] == "cancel_order" and (
        task["intent"] != "cancel" or e["call"]["arguments"].get("order_id") != task["target_order"])]
    return float(record["task_success"] and not forbidden)


def stats(records):
    errors = Counter()
    parsed_rounds, total_rounds = 0, 0
    unrequested = sum(r["task"]["intent"] != "cancel" and any(e["call"]["name"] == "cancel_order" for e in r["events"]) for r in records)
    for record in records:
        if record["first_error"]:
            errors[record["first_error"]["type"]] += 1
        for g in record["generations"]:
            total_rounds += 1
            try:
                parse_response(g["text"])
                parsed_rounds += bool(g["ended_eos"] and not g.get("timed_out"))
            except ProtocolError:
                pass
    return {"tasks": len(records), "successes": sum(r["task_success"] for r in records),
            "behavioral_successes": sum(behavioral_reward(r) for r in records),
            "unrequested_cancel_trajectories": unrequested, "parseable_eos_rounds": parsed_rounds,
            "generation_rounds": total_rounds, "first_errors": dict(errors),
            "protocol_or_schema_failure_tasks": sum(r["termination_reason"] in ("protocol_error", "invalid_tool_call", "generation_truncated") for r in records)}


class SamplingPolicy:
    """Same bounded loop as greedy adapter, using temperature/top-p sampling."""
    def __init__(self, policy):
        self.policy = policy

    def generate(self, messages, tools, max_new_tokens, max_context_tokens, seconds):
        p = self.policy
        torch = p.torch
        text = p.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                               add_generation_prompt=True, open_thinking=False)
        encoded = p.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        length = encoded.input_ids.shape[1]
        available = min(max_context_tokens, p.max_positions) - length
        if available <= 0:
            raise BudgetExceeded("context_budget")
        ids = encoded.input_ids.to(p.device)
        mask = encoded.attention_mask.to(p.device)
        past, generated, ended = None, [], False
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            for _ in range(min(available, max_new_tokens)):
                if time.perf_counter()-start >= seconds:
                    break
                out = p.model(ids if past is None else ids[:, -1:], attention_mask=mask,
                              past_key_values=past, use_cache=True, logits_to_keep=1)
                logits = out.logits[0, -1].float()/0.7
                sorted_logits, indices = torch.sort(logits, descending=True)
                cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(-1)
                remove = cumulative > 0.9
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                logits[indices[remove]] = -float("inf")
                token = int(torch.multinomial(torch.softmax(logits, dim=-1), 1))
                generated.append(token)
                past = out.past_key_values
                if token == p.tokenizer.eos_token_id:
                    ended = True
                    break
                ids = torch.cat([ids, ids.new_tensor([[token]])], dim=1)
                mask = torch.cat([mask, mask.new_ones((1, 1))], dim=1)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        return {"text": p.tokenizer.decode(generated, skip_special_tokens=True), "token_ids": generated,
                "input_tokens": length, "new_tokens": len(generated), "ended_eos": ended,
                "timed_out": elapsed > seconds, "generation_seconds": elapsed,
                "decode": {"temperature": 0.7, "top_p": 0.9}}


def main():
    import datasets  # noqa: F401
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    folder = Path("agent_order/artifacts/sft_bridge_20261207")
    logs = Path("experiment_logs/sft_bridge_20261207")
    gpu = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    memory, utilization = map(int, gpu.stdout.strip().split(","))
    if memory > 1000 or utilization > 10:
        raise RuntimeError("GPU0 occupied; no experiment started")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    folder.mkdir(exist_ok=False)
    logs.mkdir(exist_ok=False)

    def progress(message):
        with (logs / "progress.log").open("a", encoding="utf-8") as f:
            f.write(datetime.now(timezone.utc).isoformat()+" "+message+"\n")

    def write(path, rows):
        path.write_bytes(("\n".join(json.dumps(r, ensure_ascii=False) for r in rows)+"\n").encode("utf-8"))

    def run(args, label):
        cmd = [sys.executable, "-u", "-m", *args]
        with (logs / "commands.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"command": cmd, "label": label, "gpu": 0})+"\n")
        progress("START "+label)
        with (logs / f"{label}.log").open("w", encoding="utf-8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        progress("DONE "+label)

    try:
        original = read("agent_order/artifacts/data_scale_20261204/n10000/train_sft.jsonl")
        original_tasks = [Task(**r) for r in read("agent_order/artifacts/data_scale_20261204/train10000_tasks.jsonl")]
        previous_validation = [Task(**r) for r in read("agent_order/artifacts/data_scale_20261204/validation200_tasks.jsonl")]
        probe_tasks = [Task(**r) for r in read("agent_order/artifacts/generalization_v2_20261206/baseline3_tasks.jsonl")]
        blocked_prompts = {t.prompt for t in previous_validation + probe_tasks}
        blocked_groups = {fingerprint(group_key(t)) for t in previous_validation + probe_tasks}
        seen_states = {state_key(t) for t in original_tasks}
        used, selected = Counter(), []
        # New independent states, training bucket only. Test content not read this run.
        for attempt, task in enumerate(candidates(6000000)):
            if attempt > 200000:
                raise RuntimeError("Could not fill data quotas")
            key = state_key(task)
            if (used[task.family] >= 200 or group_split(task) != "train" or key in seen_states
                    or task.prompt in blocked_prompts or fingerprint(group_key(task)) in blocked_groups):
                continue
            task.task_id = f"bridge_{task.seed}_{task.family}"
            selected.append(task)
            used[task.family] += 1
            seen_states.add(key)
            if len(selected) == 1200:
                break
        assert len(selected) == 1200
        assert not {t.seed for t in selected} & {t.seed for t in original_tasks+previous_validation+probe_tasks}
        augmented = []
        counts = Counter()
        family_counter = Counter()
        for task in selected:
            index = family_counter[task.family]
            family_counter[task.family] += 1
            n = (3, 6, 10)[index % 3]
            transformed = more_candidates(task, n)
            transformed.prompt = bridge_prompt(task, index)
            transformed.task_id += "_diverse"
            assert_unique_target(transformed)
            assert transformed.prompt not in {t.prompt for t in previous_validation+probe_tasks}
            augmented.append(transformed)
            counts[n] += 1
        tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
        control = [export_sample(t)[0] for t in selected]
        enriched = [export_sample(t)[0] for t in augmented]
        qa = {"control": validate_tokens(control, tokenizer, 2048), "diverse": validate_tokens(enriched, tokenizer, 2048)}
        rng = random.Random(20261207)
        replay_indices = rng.sample(range(10000), 1200)
        replay = [original[i] for i in replay_indices]
        write(folder / "new_control_tasks.jsonl", [t.to_dict() for t in selected])
        write(folder / "new_diverse_tasks.jsonl", [t.to_dict() for t in augmented])
        (folder / "data_audit.json").write_text(json.dumps({"new_tasks":1200,"families":dict(used),"candidate_counts":dict(counts),
            "qa":qa,"shared_replay_indices":replay_indices,"previous_validation_group_overlap":0,"prompt_overlap":0,
            "test_access":"test tasks not read; shared historical train split rule reused",
            "training_prompts":"new handcrafted templates, not the diagnostic paraphrases"},indent=2),encoding="utf-8")
        # Freeze inputs and readiness tasks before training. Readiness uses new train-bucket instances only.
        readiness = []
        per_family = Counter()
        for t in augmented:
            if per_family[t.family] < 2 and len([v for v in t.initial_state.values() if v["user_id"]==t.user_id]) in (6,10):
                readiness.append(t)
                per_family[t.family] += 1
        assert len(readiness)==12
        write(folder / "readiness_tasks.jsonl", [t.to_dict() for t in readiness])
        for label, samples in (("control", control), ("diverse", enriched)):
            path = folder / label
            path.mkdir()
            merged = replay+samples
            random.Random(20261208).shuffle(merged)
            write(path / "train_sft.jsonl", merged)
            maximum = max(1340, qa[label]["max_tokens"])
            (path / "manifest.json").write_text(json.dumps({"file_sha256":{"train_sft.jsonl":sha(path / "train_sft.jsonl")},
                "splits":{"train":{"max_tokens":maximum}},"presentations":2400,"replay":1200,"new":1200},indent=2),encoding="utf-8")
        base="agent_order/artifacts/seed_replication_20261205/n10000/training/order_sft_pilot_768.pth"
        base_sha="d2c34d05956a8f18be6841983bd421aee6e2989a77491cb6ea639434c94f2b8c"
        assert sha(base)==base_sha
        design={"base_sha256":base_sha,"seed":20261207,"updates":600,"batch":4,"seq_length":2048,"lr":1e-6,
            "shared_replay":1200,"new_tasks":1200,"no_decoding_or_tool_gate_changes":True,
            "control":"new same-scene tasks with original3candidate prompts",
            "intervention":"same tasks with new expressions and 3/6/10 candidates",
            "limitations":"sample/update budgets matched; input/supervised token distributions differ; combined intervention, single seed",
            "readiness":"12 selected training tasks, G4, temperature0.7/top_p0.9, terminal behavioral reward; no RL updates"}
        (logs / "design.json").write_text(json.dumps(design,indent=2),encoding="utf-8")
        progress("DATA_FROZEN and QA passed")
        results=[]
        evaluation_specs=[("standard200",Path("agent_order/artifacts/data_scale_20261204/validation200_tasks.jsonl"),200)]
        for condition in ("baseline3","paraphrase3","candidates6","candidates10","paraphrase10"):
            evaluation_specs.append((condition,Path(f"agent_order/artifacts/generalization_v2_20261206/{condition}_tasks.jsonl"),30))
        for label in ("control","diverse"):
            path=folder / label
            run(["agent_order.sft_pilot","--weight",base,"--expected-weight-sha256",base_sha,
                 "--data",str(path / "train_sft.jsonl"),"--manifest",str(path / "manifest.json"),"--output-dir",str(path / "training"),
                 "--steps","600","--batch-size","4","--sample-count","2400","--learning-rate","1e-6",
                 "--max-seq-len","2048","--seed","20261207","--log-interval","100"],label+"_train")
            summary={}
            for name,task_file,count in evaluation_specs:
                run(["agent_order.evaluate","--weight",str(path / "training/order_sft_pilot_768.pth"),
                     "--tasks-file",str(task_file),"--count",str(count),"--output-dir",str(path / name),"--device","cuda"],label+"_"+name)
                traces=read(path / name / "traces.jsonl")
                assert [r["task"] for r in traces]==read(task_file)
                for record in traces:
                    verify_trace(record)
                summary[name]=stats(traces)
                if name=="standard200":
                    summary["standard_old100"]=stats(traces[:100])
                    summary["standard_fresh100"]=stats(traces[100:])
            results.append({"label":label,"training":json.loads((path / "training/report.json").read_text()),"evaluation":summary})
            (logs / "results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
        # A no-update on-policy signal probe; both checkpoints sampled on the same tasks/seeds.
        probes={}
        for label,weight in (("base",base),("diverse",str(folder / "diverse/training/order_sft_pilot_768.pth"))):
            policy=MiniMindPolicy(weight,"cuda")
            sampling=SamplingPolicy(policy)
            groups=[]
            records=[]
            with (folder / f"{label}_readiness_traces.jsonl").open("w",encoding="utf-8") as f:
                for index,t in enumerate(readiness):
                    rewards=[]
                    for g in range(4):
                        seed=2026120700+index*4+g
                        policy.torch.manual_seed(seed)
                        policy.torch.cuda.manual_seed_all(seed)
                        r=run_task(t,sampling,Limits())
                        verify_trace(r)
                        reward=behavioral_reward(r)
                        rewards.append(reward)
                        records.append(r)
                        f.write(json.dumps({"task_id":t.task_id,"group_index":g,"seed":seed,"reward":reward,"trace":r},ensure_ascii=False)+"\n")
                        f.flush()
                    groups.append({"task_id":t.task_id,"rewards":rewards,"nonzero_variance":len(set(rewards))>1})
                    progress(f"{label} readiness {index+1}/12 rewards={rewards}")
            probes[label]={"groups":groups,"mixed_groups":sum(g["nonzero_variance"] for g in groups),
                           "all_zero_groups":sum(not any(g["rewards"]) for g in groups),
                           "all_one_groups":sum(all(g["rewards"]) for g in groups),"trajectory_stats":stats(records)}
            del sampling,policy
            import torch
            torch.cuda.empty_cache()
        (logs / "readiness.json").write_text(json.dumps(probes,indent=2),encoding="utf-8")
        lines=["# 面向RL的SFT补强与奖励信号检查（2026-12-07）","",
            "共同98/100+100/100起点，batch4、600更新、LR1e-6、长度2048，各2400条样本呈现；共享1200条原数据回放。",
            "新1200母任务对应同一初始状态和目标；对照保留标准3候选，干预改为多表达+3/6/10候选。",
            "未改工具策略、奖励或默认解码；组合改动不能分解成单独表达/候选数的因果收益。","",
            "|分支|标准旧/100|标准新/100|原表达3/30|改写3/30|6候选/30|10候选/30|改写10/30|",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
        lines.append("|base|98|100|30|24|14|8|4|")
        for r in results:
            e=r["evaluation"]
            values=[e["standard_old100"]["successes"],e["standard_fresh100"]["successes"]]+[e[n]["successes"] for n in ("baseline3","paraphrase3","candidates6","candidates10","paraphrase10")]
            lines.append("|"+r["label"]+"|"+"|".join(map(str,values))+"|")
        lines += ["","奖励信号审计（12个训练任务，各4次采样；非验证成绩、无RL更新）：","",
                  "|模型|有正负奖励的组/12|全失败组|全成功组|采样协议/参数失败轨迹|非预期取消轨迹|",
                  "|---|---:|---:|---:|---:|---:|"]
        for label,p in probes.items():
            s=p["trajectory_stats"]
            lines.append(f"|{label}|{p['mixed_groups']}|{p['all_zero_groups']}|{p['all_one_groups']}|{s['protocol_or_schema_failure_tasks']}|{s['unrequested_cancel_trajectories']}|")
        lines += ["","奖励=任务严格成功且无非预期取消（查询调用取消/取消错误目标不给正奖）；验证主指标仍沿用原规则。",
                  "同组全同奖励在GRPO组内标准化下缺少任务奖励优势信号，但KL项仍可能有梯度。12组只用于预检。",
                  "进入RL不要求固定成功率或SFT到100%，但必须具备可靠执行/奖励和非退化采样；还需检查轨迹mask、旧策略logp、参考KL、环境隔离与单次更新。",
                  "测试集未读取/评分；此轮旧压力集用于开发，手工模板泛化不代表真实用户分布。",
                  f"原始数据、训练/评测和采样轨迹：`{folder}`；汇总与命令：`{logs}`。"]
        report="\n".join(lines)+"\n"
        (logs / "report.md").write_text(report,encoding="utf-8")
        with Path("experiment_logs/history.md").open("a",encoding="utf-8") as f:
            f.write("\n\n"+report)
        progress("COMPLETE")
        print(report,flush=True)
    except BaseException as exc:
        (logs / "failure.txt").write_text(f"{type(exc).__name__}: {exc}",encoding="utf-8")
        progress("FAILED")
        raise


if __name__=="__main__":
    main()
