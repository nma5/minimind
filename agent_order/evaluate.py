"""Bounded real-model evaluation; no hidden task data is passed to policy."""
import argparse
from collections import Counter
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import time

from .environment import OrderEnvironment, validate_call
from .protocol import PROTOCOL, ProtocolError, parse_response
from .tasks import Task, generate_tasks
from .verifier import verify


@dataclass
class Limits:
    max_turns: int = 5
    max_calls: int = 4
    max_context_tokens: int = 2048
    max_new_tokens: int = 256
    max_total_new_tokens: int = 1024
    max_seconds: float = 120.0

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (
                self.max_turns, self.max_calls, self.max_context_tokens,
                self.max_new_tokens, self.max_total_new_tokens)) or self.max_seconds <= 0:
            raise ValueError("Budgets must be positive")


class BudgetExceeded(RuntimeError):
    pass


def run_task(task, policy, limits):
    env = OrderEnvironment(task.initial_state, task.user_id, task.query_timeouts)
    messages, tools = task.public_messages()
    messages[0]["content"] += "\n" + PROTOCOL
    generations, final_response, first_error = [], None, None
    generated = 0
    reason = "max_turns"
    started = time.perf_counter()
    for turn in range(limits.max_turns):
        remaining_time = limits.max_seconds - (time.perf_counter() - started)
        if remaining_time <= 0:
            reason = "timeout"
            break
        remaining = limits.max_total_new_tokens - generated
        if remaining <= 0:
            reason = "total_token_budget"
            break
        try:
            # policy only sees public messages/tools/budgets, never task/goal.
            output = policy.generate(copy.deepcopy(messages), copy.deepcopy(tools),
                                     min(limits.max_new_tokens, remaining),
                                     limits.max_context_tokens, remaining_time)
        except BudgetExceeded as exc:
            reason = str(exc)
            break
        generations.append({"turn": turn + 1, **output})
        generated += output["new_tokens"]
        if output.get("timed_out") or time.perf_counter() - started > limits.max_seconds:
            reason = "timeout"
            break
        if not output["ended_eos"]:
            reason = "generation_truncated"
            break
        try:
            kind, value = parse_response(output["text"])
        except ProtocolError as exc:
            reason = "protocol_error"
            first_error = first_error or {"turn": turn + 1, "type": str(exc)}
            break
        messages.append({"role": "assistant", "content": output["text"]})
        if kind == "final":
            final_response, reason = value, "final_response"
            break
        # Validate whole batch before any side effects; budgets cannot execute a prefix.
        if len(env.events) + len(value) > limits.max_calls:
            reason = "max_calls"
            break
        errors = [validate_call(c, env.allowed_tools) for c in value]
        if any(errors):
            reason = "invalid_tool_call"
            first_error = first_error or {"turn": turn + 1, "type": next(e for e in errors if e)}
            break
        for item in value:
            if item["name"] == "cancel_order" and item["arguments"]["order_id"] != task.target_order:
                first_error = first_error or {"turn": turn + 1, "type": "wrong_target"}
            result = env.execute(item)
            if result.get("error") == "order_not_found":
                first_error = first_error or {"turn": turn + 1, "type": "unknown_order"}
            messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})
    verdict = verify(task, env.snapshot(), final_response, reason)
    if not verdict["task_success"] and first_error is None:
        first_error = {"turn": len(generations), "type": (
            "state_mismatch" if reason == "final_response" and not verdict["checks"]["expected_state"]
            else "final_result_mismatch" if reason == "final_response" else reason)}
    return {"source": "model_evaluation", "task": task.to_dict(), "messages": messages,
            "generations": generations, "events": env.events, "final_state": env.snapshot(),
            "final_response": final_response, "termination_reason": reason,
            "first_error": first_error, "new_tokens": generated,
            "elapsed_seconds": time.perf_counter() - started, **verdict}


class MiniMindPolicy:
    def __init__(self, weight, device="cuda", hidden_size=768, layers=8):
        # Preserve local Windows DLL import order.
        import datasets  # noqa: F401
        import torch
        from transformers import AutoTokenizer
        from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
        root = Path(__file__).resolve().parents[1]
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
        config = MiniMindConfig(hidden_size=hidden_size, num_hidden_layers=layers, use_moe=False)
        if len(self.tokenizer) != config.vocab_size:
            raise ValueError("Tokenizer/config vocabulary mismatch")
        self.model = MiniMindForCausalLM(config)
        state = torch.load(weight, map_location="cpu", weights_only=True)
        if "model" in state:
            raise ValueError("Provide pure exported weights, not a resume checkpoint")
        self.model.load_state_dict(state, strict=True)
        if not torch.equal(state["model.embed_tokens.weight"], state["lm_head.weight"]):
            raise ValueError("Tied embedding/head checkpoint values differ")
        self.model = self.model.to(device=device, dtype=torch.float16 if device.startswith("cuda") else torch.float32).eval()
        self.max_positions = config.max_position_embeddings
        digest = hashlib.sha256()
        with open(weight, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        self.metadata = {"weight": str(Path(weight).resolve()), "weight_sha256": digest.hexdigest(),
                         "config": config.to_dict(), "torch": torch.__version__, "device": device,
                         "tokenizer_sha256": hashlib.sha256((root / "model/tokenizer.json").read_bytes()).hexdigest(),
                         "template_sha256": hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest(),
                         "decode": {"do_sample": False, "use_cache": True, "repetition_penalty": 1.0}}

    def generate(self, messages, tools, max_new_tokens, max_context_tokens, seconds):
        torch = self.torch
        text = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
            add_generation_prompt=True, open_thinking=False)
        encoded = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        length = encoded.input_ids.shape[1]
        available = min(max_context_tokens, self.max_positions) - length
        if available <= 0:
            raise BudgetExceeded("context_budget")
        count = min(available, max_new_tokens)
        ids = encoded.input_ids.to(self.device)
        mask = encoded.attention_mask.to(self.device)
        past, generated, ended = None, [], False
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            for _ in range(count):
                if time.perf_counter() - start >= seconds:
                    break
                out = self.model(ids if past is None else ids[:, -1:], attention_mask=mask,
                                 past_key_values=past, use_cache=True, logits_to_keep=1)
                token = int(out.logits[0, -1].argmax())
                generated.append(token)
                past = out.past_key_values
                if token == self.tokenizer.eos_token_id:
                    ended = True
                    break
                ids = torch.cat([ids, ids.new_tensor([[token]])], dim=1)
                mask = torch.cat([mask, mask.new_ones((1, 1))], dim=1)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return {"text": self.tokenizer.decode(generated, skip_special_tokens=True),
                "token_ids": generated, "input_tokens": length, "new_tokens": len(generated),
                "ended_eos": ended, "timed_out": elapsed > seconds, "generation_seconds": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--tasks-file", type=Path, help="Fixed task JSONL; use --count as an optional prefix limit")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    if args.tasks_file:
        task_bytes = args.tasks_file.read_bytes()
        tasks = [Task(**json.loads(line)) for line in task_bytes.decode("utf-8").splitlines() if line][:args.count]
        if not tasks:
            parser.error("Task file is empty")
        task_set = {"path": str(args.tasks_file.resolve()), "sha256": hashlib.sha256(task_bytes).hexdigest(),
                    "selected_count": len(tasks)}
    else:
        tasks = generate_tasks(args.count, args.seed)
        task_set = "development_fixtures_not_frozen_test"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory must be empty: use a new experiment ID")
    policy = MiniMindPolicy(args.weight, args.device, args.hidden_size, args.layers)
    random.seed(args.seed)
    policy.torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        policy.torch.cuda.reset_peak_memory_stats()
    limits = Limits()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run.json").write_text(json.dumps({"model": policy.metadata,
        "limits": vars(limits), "seed": args.seed, "task_set": task_set,
        "protocol": PROTOCOL}, ensure_ascii=False, indent=2), encoding="utf-8")
    records = []
    with (args.output_dir / "traces.jsonl").open("w", encoding="utf-8") as stream:
        for task in tasks:
            record = run_task(task, policy, limits)
            records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{task.task_id}: success={record['task_success']} stop={record['termination_reason']}", flush=True)
    summary = {"source": "real_model_development_baseline", "tasks": len(records),
        "successes": sum(r["task_success"] for r in records),
        "success_rate": sum(r["task_success"] for r in records) / len(records),
        "termination_counts": dict(Counter(r["termination_reason"] for r in records)),
        "first_error_counts": dict(Counter(r["first_error"]["type"] for r in records if r["first_error"])),
        "by_family": {f: {"tasks": sum(r["task"]["family"] == f for r in records),
                           "successes": sum(r["task"]["family"] == f and r["task_success"] for r in records)}
                      for f in sorted({r["task"]["family"] for r in records})},
        "peak_cuda_allocated_bytes": policy.torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
