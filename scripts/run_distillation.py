"""Run forward KL distillation from MoE teacher to dense student.

Usage:
    python scripts/run_distillation.py \
        --teacher Qwen/Qwen3-30B-A3B \
        --student checkpoints/dense_student \
        --dataset HuggingFaceFW/fineweb-edu \
        --total-steps 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from densify.distillation import DistillConfig, distill
from densify.teacher_loader import load_teacher_model, load_tokenizer


def build_dataloader(
    dataset_name: str,
    tokenizer,
    seq_length: int = 4096,
    batch_size: int = 4,
    max_samples: int | None = None,
    split: str = "train",
    streaming: bool = True,
):
    """Build a DataLoader from a HuggingFace text dataset."""
    ds = load_dataset(dataset_name, split=split, streaming=streaming)
    if max_samples is not None and not streaming:
        ds = ds.select(range(min(max_samples, len(ds))))

    def collate(examples):
        texts = [ex.get("text", "") for ex in examples]
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=seq_length,
        )
        return enc

    if streaming:
        def gen():
            batch = []
            for ex in ds:
                batch.append(ex)
                if len(batch) == batch_size:
                    yield collate(batch)
                    batch = []
            if batch:
                yield collate(batch)
        return gen
    else:
        return DataLoader(ds, batch_size=batch_size, collate_fn=collate, shuffle=True)


def main():
    parser = argparse.ArgumentParser(description="Distill MoE teacher to dense student")
    parser.add_argument("--teacher", type=str, required=True, help="Teacher model ID")
    parser.add_argument("--student", type=str, required=True, help="Student model path")
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--total-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-length", type=int, default=4096)
    parser.add_argument("--loss", type=str, default="forward_kl", choices=["forward_kl", "reverse_kl"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir or args.student + "_distilled")

    print(f"Teacher: {args.teacher}")
    print(f"Student: {args.student}")
    print(f"Steps:   {args.total_steps}")
    print(f"Loss:    {args.loss}")

    print("\nLoading tokenizer...")
    tokenizer = load_tokenizer(args.teacher)

    print("Loading teacher (frozen)...")
    teacher = load_teacher_model(args.teacher, torch_dtype="bfloat16")

    print("Loading student...")
    student = load_teacher_model(args.student, torch_dtype="bfloat16")
    student.train()
    for p in student.parameters():
        p.requires_grad_(True)

    device = next(teacher.parameters()).device

    print(f"\nPreparing data from {args.dataset}...")
    dataloader_factory = build_dataloader(
        dataset_name=args.dataset,
        tokenizer=tokenizer,
        seq_length=args.seq_length,
        batch_size=args.batch_size,
        streaming=True,
    )

    cfg = DistillConfig(
        learning_rate=args.lr,
        total_steps=args.total_steps,
        loss_type=args.loss,
    )

    print("\nStarting distillation...")
    logs = distill(
        teacher=teacher,
        student=student,
        train_dataloader=dataloader_factory(),
        cfg=cfg,
        device=device,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    with (output_dir / "distillation_logs.json").open("w") as f:
        json.dump(logs, f, indent=2)

    final_loss = logs[-1]["loss"] if logs else float("nan")
    print(f"\nDistillation complete. Final loss: {final_loss:.4f}")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
