"""Run a bounded, full-parameter SFT resource pilot on the audited order data."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import random
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Subset, Dataset as TorchDataset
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


class IndexedDataset(TorchDataset):
    """Expose actual sampler indices without changing the underlying SFT data."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        inputs, labels = self.dataset[index]
        return inputs, labels, index


class ExperimentLog:
    def __init__(self, root, output_dir, run_id):
        log_dir = root / "experiment_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.paths = [log_dir / "runs.jsonl", output_dir / "steps.jsonl"]
        self.human_paths = [log_dir / "runs.log", output_dir / "train.log"]
        self.run_id = run_id

    def write(self, event, **fields):
        row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "run_id": self.run_id, "event": event, **fields}
        line = json.dumps(row, ensure_ascii=False) + "\n"
        for path in self.paths:
            with path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(line)
                stream.flush()
        if event == "started":
            human = (f"[{row['timestamp_utc']}] START run={self.run_id} "
                     f"steps={fields.get('steps')} sample_limit={fields.get('sample_limit')} "
                     f"seq={fields.get('max_seq_len')} lr={fields.get('learning_rate')} "
                     f"gpu={fields.get('visible_cuda_device')}\n")
        elif event == "step":
            human = (f"[{row['timestamp_utc']}] STEP {fields['step']} "
                     f"loss={fields['loss']:.6f} grad_norm={fields['grad_norm']:.4f} "
                     f"seconds={fields['seconds']:.3f}\n")
        elif event == "failed":
            human = (f"[{row['timestamp_utc']}] FAILED step={fields.get('step')} "
                     f"{fields.get('error_type')}: {fields.get('error')}\n")
        else:
            human = (f"[{row['timestamp_utc']}] DONE steps={fields.get('steps')} "
                     f"loss={fields.get('loss_last', float('nan')):.6f} "
                     f"time={fields.get('seconds_total', float('nan')):.2f}s "
                     f"peak_mem={fields.get('peak_torch_allocated_mib', float('nan')):.2f}MiB "
                     f"checkpoint={fields.get('checkpoint_sha256', '')}\n")
        for path in self.human_paths:
            with path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(human)
                stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--expected-weight-sha256", default="5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--checkpoint-steps", type=int, nargs="*", default=[])
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--sample-count", type=int, default=0,
                        help="Use the first N rows repeatedly; 0 uses the full shuffled dataset")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    if (args.steps < 1 or args.log_interval < 1 or args.max_seq_len < 1 or args.sample_count < 0
            or args.batch_size < 1 or args.accumulation_steps < 1):
        parser.error("steps/log interval/batch/accumulation/length must be positive; sample count nonnegative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be empty")
    if any(step < 1 or step > args.steps for step in args.checkpoint_steps):
        parser.error("checkpoint steps must be within training updates")
    if not torch.cuda.is_available():
        parser.error("This pilot requires CUDA")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    train_stats = manifest["splits"]["train"]
    if args.max_seq_len < train_stats["max_tokens"]:
        parser.error(f"max-seq-len {args.max_seq_len} would truncate audited max {train_stats['max_tokens']}")
    if sha256(args.data) != manifest["file_sha256"][args.data.name]:
        parser.error("Training data checksum does not match manifest")
    base_sha = sha256(args.weight)
    if base_sha != args.expected_weight_sha256:
        parser.error(f"Weight checksum {base_sha} does not match expected {args.expected_weight_sha256}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    root = Path(__file__).resolve().parents[1]
    logger = ExperimentLog(root, args.output_dir, args.output_dir.name)
    logger.write("started", steps=args.steps, sample_limit=args.sample_count,
                 batch_size=args.batch_size, accumulation_steps=args.accumulation_steps,
                 effective_batch_size=args.batch_size * args.accumulation_steps,
                 max_seq_len=args.max_seq_len, learning_rate=args.learning_rate,
                 seed=args.seed, base_weight=str(args.weight), data=str(args.data),
                 base_weight_sha256=base_sha, data_sha256=sha256(args.data),
                 device="cuda", visible_cuda_device=(os.environ.get("CUDA_VISIBLE_DEVICES")
                                                       or str(torch.cuda.current_device())))
    tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line]
    with patch.object(lm_dataset, "load_dataset", side_effect=lambda *a, **kw:
                      Dataset.from_list(rows, features=kw["features"])):
        dataset = lm_dataset.SFTDataset("in_memory_pilot.jsonl", tokenizer,
                                        max_length=args.max_seq_len, remove_empty_think=False)
    use_fixed_subset = args.sample_count > 0
    train_data = Subset(dataset, range(min(args.sample_count, len(dataset)))) if use_fixed_subset else dataset
    # Keep sample order independent of micro-batch boundaries and model RNG.
    sampler_generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(IndexedDataset(train_data), batch_size=args.batch_size, shuffle=not use_fixed_subset,
                        generator=sampler_generator,
                        num_workers=0, pin_memory=True)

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
    processed_samples, processed_tokens, supervised_tokens, skipped_updates = 0, 0, 0, 0
    sample_indices = []
    for step in range(args.steps):
        tick = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        micro_losses = []
        try:
            batches = []
            for _ in range(args.accumulation_steps):
                try:
                    input_ids, labels, indices = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    input_ids, labels, indices = next(iterator)
                sample_indices.extend(indices.tolist())
                batches.append((input_ids, labels))
            # CE is reduced over supervised shifted tokens, not over examples.
            # Weight each micro-batch by that count to match a single large batch.
            counts = [int((labels[:, 1:] != -100).sum()) for _, labels in batches]
            token_count = sum(counts)
            if token_count == 0:
                raise ValueError("No supervised tokens in update")
            for (input_ids, labels), count in zip(batches, counts):
                processed_samples += input_ids.shape[0]
                processed_tokens += input_ids.numel()
                supervised_tokens += count
                input_ids = input_ids.cuda(non_blocking=True)
                labels = labels.cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    result = model(input_ids, labels=labels)
                    loss = result.loss + result.aux_loss
                scaler.scale(loss * (count / token_count)).backward()
                micro_losses.append(float(loss.detach().float().item()) * count / token_count)
                del input_ids, labels, result, loss
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped_updates += int(scaler.get_scale() < scale_before)
            torch.cuda.synchronize()
            losses.append(sum(micro_losses))
            step_times.append(time.perf_counter() - tick)
            logger.write("step", step=step + 1, loss=losses[-1],
                         grad_norm=float(grad_norm), seconds=step_times[-1])
            if (step + 1) % args.log_interval == 0 or step + 1 == args.steps:
                print(json.dumps({"step": step + 1, "loss": losses[-1],
                                  "grad_norm": float(grad_norm), "seconds": step_times[-1]}), flush=True)
            del grad_norm
            if step + 1 in args.checkpoint_steps:
                path = args.output_dir / f"step_{step+1:04d}.pth"
                torch.save({k: v.detach().half().cpu() for k, v in model.state_dict().items()}, path)
                with (args.output_dir / "checkpoints.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step+1, "path": str(path), "sha256": sha256(path),
                                        "type": "fp16 model export, not optimizer resume"}) + "\n")
        except Exception as exc:
            logger.write("failed", step=step + 1, error_type=type(exc).__name__, error=str(exc))
            raise

    total_seconds = time.perf_counter() - started
    peak_bytes = torch.cuda.max_memory_allocated()
    index_path = args.output_dir / "sample_indices.json"
    index_path.write_text(json.dumps(sample_indices), encoding="utf-8")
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
        "base_weight_sha256": base_sha, "training_data_sha256": sha256(args.data),
        "steps": args.steps, "log_interval": args.log_interval,
        "checkpoint_steps": args.checkpoint_steps,
        "batch_size": args.batch_size, "accumulation_steps": args.accumulation_steps,
        "effective_batch_size": args.batch_size * args.accumulation_steps,
        "loss_normalization": "supervised shifted tokens across the whole accumulation group",
        "sampler_seed": args.seed, "processed_samples": processed_samples,
        "unique_samples_seen": len(set(sample_indices)), "sample_indices_sha256": sha256(index_path),
        "processed_padded_tokens": processed_tokens, "supervised_tokens": supervised_tokens,
        "skipped_updates": skipped_updates,
        "samples_per_second": processed_samples / total_seconds,
        "padded_tokens_per_second": processed_tokens / total_seconds,
        "max_seq_len": args.max_seq_len,
        "sample_count": len(train_data), "fixed_order": use_fixed_subset,
        "dtype": "fp16 autocast with GradScaler", "learning_rate": args.learning_rate,
        "remove_empty_think": False,
        "loss_first": losses[0], "loss_last": losses[-1], "loss_mean": sum(losses) / len(losses),
        "seconds_total": total_seconds, "seconds_per_step_mean": sum(step_times) / len(step_times),
        "seconds_per_step_median": sorted(step_times)[len(step_times) // 2],
        "peak_torch_allocated_bytes": peak_bytes,
        "peak_torch_allocated_mib": round(peak_bytes / 1024**2, 2),
        "checkpoint_sha256": sha256(out_weight), "strict_reload": True,
        "tied_embeddings_after_reload": tied,
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.write("completed", **report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
