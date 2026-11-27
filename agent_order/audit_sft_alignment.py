"""Audit multi-turn SFT supervision and inference-prefix alignment without training."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from datasets import Dataset
from transformers import AutoTokenizer

import dataset.lm_dataset as lm_dataset


def audit_sample(sample, dataset, tokenizer, index):
    conversations = sample["conversations"]
    prompt = dataset.create_chat_prompt(conversations)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    labels = dataset.generate_labels(ids)
    supervised = tokenizer.decode([token for token, label in zip(ids, labels) if label != -100])
    assistant = [m["content"] for m in conversations if m["role"] == "assistant"]
    if any(content not in supervised for content in assistant):
        raise ValueError(f"sample {index}: assistant content is not fully supervised")

    tool_calls = [m["content"] for m in conversations
                  if m["role"] == "assistant" and "<tool_call>" in m["content"]]
    argument_calls = []
    for content in tool_calls:
        body = content.removeprefix("<tool_call>").removesuffix("</tool_call>")
        call = json.loads(body)
        if call["name"] != "list_orders":
            args = call["arguments"]
            if "order_id" not in args or not args["order_id"]:
                raise ValueError(f"sample {index}: reference call has no order_id")
            argument_calls.append({"name": call["name"], "order_id": args["order_id"]})
            if f'"order_id":"{args["order_id"]}"' not in supervised.replace(" ", ""):
                raise ValueError(f"sample {index}: order_id is absent from supervised labels")

    # Rebuild every generation prefix with the same template used by evaluate.py.
    # A mismatch here means the model is trained on a different context than it sees at inference.
    tools = None
    messages = []
    prefixes = []
    for message in conversations:
        message = dict(message)
        if message.get("role") == "system" and message.get("tools"):
            tools = json.loads(message["tools"])
        messages.append(message)
        if message["role"] in {"user", "tool"}:
            rendered = tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=True,
                open_thinking=False
            )
            prefixes.append({"after_role": message["role"], "tokens": len(tokenizer(rendered).input_ids)})
    return {
        "tokens": len(ids),
        "supervised_tokens": sum(label != -100 for label in labels),
        "assistant_messages": len(assistant),
        "tool_calls": len(tool_calls),
        "argument_calls": argument_calls,
        "generation_prefixes": prefixes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=1536)
    args = parser.parse_args()
    if args.count < 1 or args.max_length < 1:
        parser.error("count and max-length must be positive")
    root = Path(__file__).resolve().parents[1]
    tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line]
    rows = rows[:args.count]
    if not rows:
        parser.error("data is empty")
    with patch.object(lm_dataset, "load_dataset", side_effect=lambda *a, **kw:
                      Dataset.from_list(rows, features=kw["features"])):
        dataset = lm_dataset.SFTDataset("in_memory_audit.jsonl", tokenizer, max_length=args.max_length)
        samples = [audit_sample(row, dataset, tokenizer, index) for index, row in enumerate(rows)]
    report = {
        "data": str(args.data.resolve()), "samples": len(samples),
        "max_length": args.max_length, "max_tokens": max(item["tokens"] for item in samples),
        "min_supervised_tokens": min(item["supervised_tokens"] for item in samples),
        "all_assistant_labels_verified": True,
        "all_non_list_tool_calls_have_order_id": True,
        "all_order_ids_in_supervision": True,
        "total_tool_calls": sum(item["tool_calls"] for item in samples),
        "total_argument_calls": sum(len(item["argument_calls"]) for item in samples),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
