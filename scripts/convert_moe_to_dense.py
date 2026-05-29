"""End-to-end MoE-to-dense conversion script.

Usage:
    python scripts/convert_moe_to_dense.py --config configs/moe_to_dense.yaml

Pipeline:
  1. Load MoE teacher model
  2. Extract MoE structure
  3. Calibrate expert statistics on sample data
  4. Score, select, group, merge, concatenate experts into dense FFN per layer
  5. Assemble fully dense student model
  6. (Optional) Run forward KL distillation
  7. Save the dense checkpoint
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from densify.calibration import calibrate
from densify.moe_extract import extract_moe_info
from densify.moe_to_dense import ConversionConfig, convert_model
from densify.teacher_loader import load_teacher_model, load_tokenizer


def load_calibration_texts(path: str, max_sequences: int = 512) -> list[str]:
    """Load calibration texts from a JSONL file or use a default set."""
    p = Path(path)
    if p.exists():
        texts = []
        with p.open() as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    text = obj.get("text") or obj.get("prompt") or obj.get("content", "")
                    if text:
                        texts.append(text)
                if len(texts) >= max_sequences:
                    break
        return texts

    return [
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    ] * 64


def main():
    parser = argparse.ArgumentParser(description="Convert MoE model to dense")
    parser.add_argument("--config", type=str, default="configs/moe_to_dense.yaml")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--scoring", type=str, default=None)
    parser.add_argument("--K", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--no-gram", action="store_true", help="Skip Gram matrix (disable DO methods)")
    parser.add_argument("--dry-run", action="store_true", help="Print config and MoE info, then exit")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if cfg_path.exists():
        with cfg_path.open() as f:
            raw = yaml.safe_load(f)
    else:
        raw = {}

    model_id = args.model_id or raw.get("model_id", "Qwen/Qwen3-30B-A3B")
    torch_dtype = raw.get("torch_dtype", "bfloat16")
    output_dir = Path(args.output_dir or raw.get("output_dir", "checkpoints/dense_student"))
    calib_path = raw.get("calibration_data", "data/prompts/python_smoke.jsonl")
    max_calib = raw.get("max_calib_sequences", 512)
    calib_seq_len = raw.get("calib_seq_length", 2048)
    calib_batch = raw.get("calib_batch_size", 4)

    conv_raw = raw.get("conversion", {})
    conv_cfg = ConversionConfig(
        scoring_method=args.scoring or conv_raw.get("scoring_method", "do_acp"),
        K=args.K if args.K is not None else conv_raw.get("K"),
        grouping_method=conv_raw.get("grouping_method", "round_robin"),
        scaling_method=conv_raw.get("scaling_method", "uniform"),
    )
    compute_gram = not args.no_gram

    print(f"Model:   {model_id}")
    print(f"Scoring: {conv_cfg.scoring_method}")
    print(f"K:       {conv_cfg.K or 'k (pure pruning)'}")
    print(f"Group:   {conv_cfg.grouping_method}")
    print(f"Scale:   {conv_cfg.scaling_method}")
    print(f"Output:  {output_dir}")

    print("\nLoading tokenizer...")
    tokenizer = load_tokenizer(model_id)

    print("Loading model...")
    model = load_teacher_model(model_id, torch_dtype=torch_dtype)

    print("Extracting MoE structure...")
    moe_info = extract_moe_info(model)
    print(f"  Found {len(moe_info.layers)} MoE layers, "
          f"{len(moe_info.dense_layer_indices)} dense layers")

    if moe_info.layers:
        h = moe_info.layers[0]
        print(f"  E={h.n_experts}, k={h.top_k}, d_expert={h.d_expert}, d_model={h.d_model}")
        d_dense = h.top_k * h.d_expert
        if h.shared_expert:
            d_dense += h.d_expert
        print(f"  Dense FFN intermediate dim: {d_dense}")

    if args.dry_run:
        print("\n[dry run] Exiting before calibration.")
        return

    print(f"\nLoading calibration data from {calib_path}...")
    texts = load_calibration_texts(calib_path, max_sequences=max_calib)
    print(f"  {len(texts)} calibration sequences")

    print("\nRunning calibration...")
    t0 = time.time()
    calib_stats = calibrate(
        model=model,
        moe_info=moe_info,
        tokenizer=tokenizer,
        texts=texts,
        max_length=calib_seq_len,
        batch_size=calib_batch,
        compute_gram=compute_gram,
    )
    print(f"  Calibration took {time.time() - t0:.1f}s")

    print("\nConverting MoE to dense...")
    t0 = time.time()
    model = convert_model(
        model=model,
        moe_info=moe_info,
        calib_stats=calib_stats,
        cfg=conv_cfg,
    )
    print(f"  Conversion took {time.time() - t0:.1f}s")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nDense model: {total_params / 1e9:.2f}B parameters")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving dense model to {output_dir}...")
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    meta = {
        "source_model": model_id,
        "scoring_method": conv_cfg.scoring_method,
        "K": conv_cfg.K,
        "grouping_method": conv_cfg.grouping_method,
        "scaling_method": conv_cfg.scaling_method,
        "n_moe_layers_converted": len(moe_info.layers),
        "total_params": total_params,
    }
    with (output_dir / "conversion_meta.json").open("w") as f:
        json.dump(meta, f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
