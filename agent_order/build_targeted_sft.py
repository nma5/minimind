"""Build executed training-only examples focused on order selection and status decisions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .build_sft import candidates, export_sample, fingerprint, group_key, group_split, state_key
from .tasks import FAMILIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=500000)
    args = parser.parse_args()
    if args.count < 1 or (args.output_dir.exists() and any(args.output_dir.iterdir())):
        parser.error("count must be positive and output directory must be empty")

    from transformers import AutoTokenizer
    import datasets  # noqa: F401
    root = Path(__file__).resolve().parents[1]
    tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
    quotas = {"cancel_by_attributes": args.count // 3,
              "reject_shipped": args.count // 6,
              "already_cancelled": args.count // 6,
              "shipping_by_attributes": args.count // 6,
              "recover_query_timeout": args.count - args.count // 3 - 3 * (args.count // 6)}
    chosen, used, seen_groups, seen_states = [], Counter(), set(), set()
    for task in candidates(args.seed):
        family = task.family
        if family not in quotas or used[family] >= quotas[family] or group_split(task) != "train":
            continue
        group, state = fingerprint(group_key(task)), state_key(task)
        if group in seen_groups or state in seen_states:
            continue
        task.task_id = f"targeted_{task.seed}_{family}"
        chosen.append(task)
        used[family] += 1
        seen_groups.add(group)
        seen_states.add(state)
        if len(chosen) == args.count:
            break
    if len(chosen) != args.count:
        raise RuntimeError(f"only built {len(chosen)} of {args.count} requested samples")

    samples = [export_sample(task)[0] for task in chosen]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_path = args.output_dir / "targeted_train_sft.jsonl"
    data_path.write_bytes(("\n".join(json.dumps(row, ensure_ascii=False) for row in samples) + "\n").encode())
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    manifest = {"source": "executed_programmatic_targeted_sft", "seed": args.seed,
                "count": args.count, "families": dict(used), "purpose": "order disambiguation and status decisions",
                "file_sha256": {data_path.name: data_sha},
                "splits": {"train": {"max_tokens": 1536}},
                "group_sha256": sorted(seen_groups),
                "excluded_group_overlap_with_validation": 0,
                "train_only_split_rule": "existing grouped SHA-256 split; train bucket only"}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "group_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
