"""Run a bounded, full-parameter SFT resource pilot on the audited order data."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from datasets import Dataset

import dataset.lm_dataset as lm_dataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    if args.steps < 1 or args.max_seq_len < 1:
        parser.error("steps and max-seq-len must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be empty")
    if not torch.cuda.is_available():
        parser.error("This pilot requires CUDA")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    train_stats = manifest["splits"]["train"]
    if args.max_seq_len < train_stats["max_tokens"]:
        parser.error(f"max-seq-len {args.max_seq_len} would truncate audited max {train_stats['max_tokens']}")
    if sha256(args.data) != manifest["file_sha256"][args.data.name]:
        parser.error("Training data checksum does not match manifest")
    if sha256(args.weight) != "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0":
        parser.error("Base weight checksum is not the recorded W0")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    root = Path(__file__).resolve().parents[1]
    tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line]
    with patch.object(lm_dataset, "load_dataset", side_effect=lambda *a, **kw:
                      Dataset.from_list(rows, features=kw["features"])):
        dataset = lm_dataset.SFTDataset("in_memory_pilot.jsonl", tokenizer, max_length=args.max_seq_len)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0, pin_memory=True)

    config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
    model = MiniMindForCausalLM(config)
    source_state = torch.load(args.weight, map_location="cpu", weights_only=True)
    model.load_state_dict(source_state, strict=True)
    if model.model.embed_tokens.weight.data_ptr() != model.lm_head.weight.data_ptr():
        raise RuntimeError("Embedding/head weights are not tied")
    model.to("cuda").train()
    del source_state
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda")
    losses, step_times = [], []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    iterator = iter(loader)
    for step in range(args.steps):
        try:
            input_ids, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            input_ids, labels = next(iterator)
        input_ids = input_ids.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        tick = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            result = model(input_ids, labels=labels)
            loss = result.loss + result.aux_loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        losses.append(float(loss.detach().float().item()))
        step_times.append(time.perf_counter() - tick)
        print(json.dumps({"step": step + 1, "loss": losses[-1],
                          "grad_norm": float(grad_norm), "seconds": step_times[-1]}), flush=True)
        del input_ids, labels, result, loss, grad_norm

    total_seconds = time.perf_counter() - started
    peak_bytes = torch.cuda.max_memory_allocated()
    model.eval()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    out_weight = output_dir / "order_sft_pilot_768.pth"
    torch.save({k: v.detach().half().cpu() for k, v in model.state_dict().items()}, out_weight)
    del optimizer, scaler, model
    torch.cuda.empty_cache()

    reloaded = MiniMindForCausalLM(config)
    reloaded.load_state_dict(torch.load(out_weight, map_location="cpu", weights_only=True), strict=True)
    tied = reloaded.model.embed_tokens.weight.data_ptr() == reloaded.lm_head.weight.data_ptr()
    del reloaded
    if not tied:
        raise RuntimeError("Reloaded model lost tied embedding/head weights")
    report = {
        "base_weight_sha256": sha256(args.weight), "training_data_sha256": sha256(args.data),
        "steps": args.steps, "batch_size": 1, "max_seq_len": args.max_seq_len,
        "dtype": "fp16 autocast with GradScaler", "learning_rate": args.learning_rate,
        "loss_first": losses[0], "loss_last": losses[-1], "loss_mean": sum(losses) / len(losses),
        "seconds_total": total_seconds, "seconds_per_step_mean": sum(step_times) / len(step_times),
        "seconds_per_step_median": sorted(step_times)[len(step_times) // 2],
        "peak_torch_allocated_bytes": peak_bytes,
        "peak_torch_allocated_mib": round(peak_bytes / 1024**2, 2),
        "checkpoint_sha256": sha256(out_weight), "strict_reload": True,
        "tied_embeddings_after_reload": tied,
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
