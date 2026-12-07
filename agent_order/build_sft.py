"""Generate executed SFT demonstrations with grouped, reproducible splits.

Templates/tools are shared across splits: this is a synthetic in-distribution
evaluation, not unseen-template or real-business generalization.
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import re

from .environment import ENV_VERSION, OrderEnvironment
from .protocol import PROTOCOL, parse_response
from .replay import reference_response
from .tasks import generate_tasks, reference_plan
from .verifier import verify

BUILDER_VERSION = "order-sft-v1"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def group_key(task):
    target = task.initial_state[task.target_order]
    # Same visible attribute request stays together even if status/fault changes.
    return [task.intent, target["product"], target["created_at"]]


def group_split(task):
    bucket = int(fingerprint(group_key(task))[:8], 16) % 10
    return "validation" if bucket == 0 else "test" if bucket == 1 else "train"


def state_key(task):
    # Remove arbitrary IDs and list ordering when checking duplicate scenarios.
    return fingerprint({"intent": task.intent, "target": task.initial_state[task.target_order],
        "orders": sorted(task.initial_state.values(), key=lambda o: json.dumps(o, sort_keys=True)),
        "faults": task.query_timeouts})


def candidates(seed):
    index = 0
    while True:
        # Nonoverlapping seed windows, independent of the development baseline.
        tasks = generate_tasks(6, seed + index * 6)
        for task in tasks:
            rng = random.Random(task.seed + 991)
            date_map = {date: f"2026-{month:02d}-{day:02d}" for date, (month, day) in zip(
                sorted({o["created_at"] for o in task.initial_state.values()}),
                rng.sample([(m, d) for m in range(1, 13) for d in range(1, 29)], 3))}
            for order in task.initial_state.values():
                order["created_at"] = date_map[order["created_at"]]
            # Replace against the original prompt once: a new date may equal
            # another old date and must not be substituted a second time.
            task.prompt = re.sub(r"2026-\d{2}-\d{2}",
                                 lambda match: date_map.get(match.group(0), match.group(0)), task.prompt)
            yield task
        index += 1


def select_tasks(counts, seed=100000, baseline_tasks=None):
    selected = {split: [] for split in counts}
    baseline_tasks = baseline_tasks or generate_tasks(30, 42)
    blocked_groups = {fingerprint(group_key(t)) for t in baseline_tasks}
    blocked_prompts = {t.prompt for t in baseline_tasks}
    seen = set()
    prompt_owner = {}
    # Balance the six families within each split, remainder assigned in order.
    from .tasks import FAMILIES
    quotas = {split: {family: n // 6 + (i < n % 6) for i, family in enumerate(FAMILIES)}
              for split, n in counts.items()}
    used = {split: Counter() for split in counts}
    for attempt, task in enumerate(candidates(seed)):
        if attempt > max(100000, sum(counts.values()) * 500):
            raise RuntimeError("Cannot fill requested split quotas")
        split = group_split(task)
        if split not in counts or used[split][task.family] >= quotas[split][task.family]:
            continue
        key = state_key(task)
        if (fingerprint(group_key(task)) in blocked_groups or task.prompt in blocked_prompts
                or key in seen or (task.prompt in prompt_owner and prompt_owner[task.prompt] != split)):
            continue
        task.task_id = f"{split}_{task.seed}_{task.family}"
        selected[split].append(task)
        used[split][task.family] += 1
        seen.add(key)
        prompt_owner[task.prompt] = split
        if all(len(selected[s]) == n for s, n in counts.items()):
            return selected
    raise AssertionError("Unreachable")


def export_sample(task):
    messages, tools = task.public_messages()
    messages[0]["content"] += "\n" + PROTOCOL
    messages[0]["tools"] = json.dumps(tools, ensure_ascii=False)
    env = OrderEnvironment(task.initial_state, task.user_id, task.query_timeouts)
    for action in reference_plan(task):
        text = "<tool_call>" + json.dumps(action, ensure_ascii=False, separators=(",", ":")) + "</tool_call>"
        kind, calls = parse_response(text)
        assert kind == "calls" and calls == [action]
        messages.append({"role": "assistant", "content": text})
        result = env.execute(action)
        messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False, separators=(",", ":"))})
    final = reference_response(task, env.events)
    assert verify(task, env.snapshot(), final, "final_response")["task_success"]
    final_text = json.dumps(final, ensure_ascii=False, separators=(",", ":"))
    assert parse_response(final_text) == ("final", final)
    messages.append({"role": "assistant", "content": final_text})
    # No hidden task metadata is included in the training JSONL.
    return {"conversations": messages}, {"task": task.to_dict(), "events": env.events,
        "final_state": env.snapshot(), "final_response": final,
        "source": "executed_programmatic_demonstration_not_model_prediction"}


def audit_splits(splits):
    report = {}
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            checks = {
                "group_overlap": len({fingerprint(group_key(t)) for t in splits[left]} & {fingerprint(group_key(t)) for t in splits[right]}),
                "prompt_overlap": len({t.prompt for t in splits[left]} & {t.prompt for t in splits[right]}),
                "state_overlap": len({state_key(t) for t in splits[left]} & {state_key(t) for t in splits[right]}),
                "seed_overlap": len({t.seed for t in splits[left]} & {t.seed for t in splits[right]}),
            }
            if any(checks.values()):
                raise ValueError(f"Split leakage: {left}/{right}: {checks}")
            report[f"{left}/{right}"] = checks
    return report


def validate_tokens(samples, tokenizer, max_length):
    # Exercise actual SFTDataset init/schema + __getitem__, without disk cache.
    import datasets
    import dataset.lm_dataset as lm
    from unittest.mock import patch
    random_state = random.getstate()
    try:
        with patch.object(lm, "load_dataset", side_effect=lambda *a, **kw:
                          datasets.Dataset.from_list(samples, features=kw["features"])):
            ds = lm.SFTDataset("in_memory_audit.jsonl", tokenizer, max_length=max_length)
        lengths, supervised, max_with_empty_think = [], [], 0
        for i, sample in enumerate(samples):
            prompt = ds.create_chat_prompt(sample["conversations"])
            # Keep all empty think markers: worst-case stochastic preprocessing.
            ids = tokenizer(prompt).input_ids
            if len(ids) > max_length:
                raise ValueError(f"Sample {i} requires {len(ids)} tokens, exceeds {max_length}; no truncation allowed")
            labels = ds.generate_labels(ids)
            # Independently reconstruct expected assistant-only supervision text.
            expected = []
            for message in sample["conversations"]:
                if message["role"] == "assistant":
                    expected.append("<think>\n\n</think>\n\n" + message["content"] + tokenizer.eos_token + "\n")
            actual = tokenizer.decode([label for label in labels if label != -100])
            if actual != "".join(expected):
                raise ValueError(f"Sample {i}: assistant-only label mismatch")
            lengths.append(len(ids))
            max_with_empty_think = max(max_with_empty_think, len(ids))
            # Both outcomes of empty-think preprocessing must retain final answer.
            for random_seed in (1, 42):
                random.seed(random_seed)
                x, y = ds[i]
                text = tokenizer.decode(y[y != -100].tolist())
                if sample["conversations"][-1]["content"] not in text:
                    raise ValueError("Final answer truncated or not supervised")
                if (y[x == tokenizer.pad_token_id] != -100).any():
                    raise ValueError("Padding receives supervision")
            supervised.append(sum(label != -100 for label in labels))
        ordered = sorted(lengths)
        return {"samples": len(samples), "min_tokens": min(lengths),
                "p50_tokens": ordered[len(ordered) // 2], "p95_tokens": ordered[int((len(ordered) - 1) * .95)],
                "max_tokens": max_with_empty_think, "mean_supervised_tokens": sum(supervised) / len(supervised),
                "samples_over_1024_tokens": sum(n > 1024 for n in lengths),
                "all_replayed_success": True, "assistant_only_labels_verified": True,
                "final_answer_preserved": True, "truncated_samples": 0}
    finally:
        random.setstate(random_state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=1000)
    parser.add_argument("--validation-count", type=int, default=100)
    parser.add_argument("--test-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()
    counts = {"train": args.train_count, "validation": args.validation_count, "test": args.test_count}
    if any(n < 1 for n in counts.values()) or args.max_length < 1:
        parser.error("Counts and max length must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output directory must be empty")
    import datasets  # noqa: F401 -- Windows DLL import order
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[1]
    tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
    splits = select_tasks(counts, args.seed)
    manifest = {"builder_version": BUILDER_VERSION, "environment_version": ENV_VERSION,
        "seed": args.seed, "max_length": args.max_length,
        "split_rule": "sha256(intent,product,date) bucket: 0 validation,1 test,2..9 train; seed42 dev groups excluded",
        "limitation": "Shared templates/tools; synthetic held-out attribute groups, not unseen-template generalization",
        "cross_split_audit": audit_splits(splits), "splits": {},
        "tokenizer_sha256": hashlib.sha256((root / "model/tokenizer.json").read_bytes()).hexdigest(),
        "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "protocol_sha256": hashlib.sha256(PROTOCOL.encode()).hexdigest()}
    prepared = {}
    for split, tasks in splits.items():
        exported = [export_sample(task) for task in tasks]
        samples, records = [e[0] for e in exported], [e[1] for e in exported]
        stats = validate_tokens(samples, tokenizer, args.max_length)
        stats["families"] = dict(Counter(t.family for t in tasks))
        stats["unique_attribute_groups"] = len({fingerprint(group_key(t)) for t in tasks})
        stats["repeated_prompts_within_split"] = len(tasks) - len({t.prompt for t in tasks})
        manifest["splits"][split] = stats
        prepared[split] = {"sft": samples, "tasks": [t.to_dict() for t in tasks], "references": records}
        print(split, json.dumps(stats, ensure_ascii=False), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, outputs in prepared.items():
        for name, rows in outputs.items():
            path = args.output_dir / f"{split}_{name}.jsonl"
            content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
            # Use the exact hashed bytes on Windows too (no LF -> CRLF conversion).
            encoded = content.encode("utf-8")
            path.write_bytes(encoded)
            manifest.setdefault("file_sha256", {})[path.name] = hashlib.sha256(encoded).hexdigest()
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved audited data: {args.output_dir}")


if __name__ == "__main__":
    main()
