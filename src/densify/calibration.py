"""Collect calibration statistics from an MoE model.

Runs a forward pass over calibration data and collects per-layer:
  - Router softmax probabilities (aggregated into per-expert sums)
  - Expert selection indicators
  - Expert output norms
  - Pairwise expert output Gram matrix (for D-Optimal selection)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm

from densify.expert_scoring import LayerCalibStats
from densify.moe_extract import MoELayerHandle, MoEModelInfo


@torch.no_grad()
def _router_probs(handle: MoELayerHandle, x: Tensor) -> Tensor:
    """Compute softmax router probabilities for input x.

    Args:
        handle: MoE layer handle.
        x: input hidden states, shape (..., d_model).

    Returns:
        Softmax probabilities, shape (..., E).
    """
    router = handle.router
    if hasattr(router, "weight"):
        logits = F.linear(x.float(), router.weight.float(), getattr(router, "bias", None))
    else:
        logits = router(x.float())
        if hasattr(logits, "logits"):
            logits = logits.logits
        if isinstance(logits, tuple):
            logits = logits[0]
    return F.softmax(logits, dim=-1)


@torch.no_grad()
def _collect_layer_stats(
    handle: MoELayerHandle,
    hidden_states_batches: list[Tensor],
    compute_gram: bool = True,
) -> LayerCalibStats:
    """Collect calibration statistics for one MoE layer.

    For each batch of hidden states (the input to this MoE layer), computes
    router probs and optionally runs all experts to build the Gram matrix.
    """
    E = handle.n_experts
    k = handle.top_k
    d = handle.d_model
    device = hidden_states_batches[0].device

    selection_count = torch.zeros(E, device=device)
    prob_sum_all = torch.zeros(E, device=device)
    prob_sum_selected = torch.zeros(E, device=device)
    output_norm_sq_sum = torch.zeros(E, device=device)
    output_norm_sq_count = torch.zeros(E, device=device)
    gram = torch.zeros(E, E, device=device) if compute_gram else torch.zeros(1, 1, device=device)
    n_tokens = 0
    gram_count = 0

    for x_batch in hidden_states_batches:
        x_flat = x_batch.reshape(-1, d).float()
        B = x_flat.shape[0]
        n_tokens += B

        probs = _router_probs(handle, x_flat)  # (B, E)
        topk_vals, topk_idx = probs.topk(k, dim=-1)  # (B, k)

        prob_sum_all += probs.sum(dim=0)

        mask = torch.zeros(B, E, device=device)
        mask.scatter_(1, topk_idx, 1.0)
        selection_count += mask.sum(dim=0)
        prob_sum_selected += (probs * mask).sum(dim=0)

        if compute_gram:
            expert_outputs = torch.zeros(E, B, d, device=device)
            for e_idx, expert in enumerate(handle.experts):
                out = expert.forward(x_flat)  # (B, d)
                expert_outputs[e_idx] = out.float()
                output_norm_sq_sum[e_idx] += out.float().pow(2).sum(dim=-1).sum()
                output_norm_sq_count[e_idx] += B

            gram += torch.einsum("ebd,fbd->ef", expert_outputs, expert_outputs)
            gram_count += B
        else:
            for e_idx, expert in enumerate(handle.experts):
                e_mask = mask[:, e_idx].bool()
                if e_mask.any():
                    out = expert.forward(x_flat[e_mask])
                    output_norm_sq_sum[e_idx] += out.float().pow(2).sum(dim=-1).sum()
                    output_norm_sq_count[e_idx] += e_mask.sum()

    if gram_count > 0:
        gram /= gram_count
    output_mean_gram = gram.cpu()

    return LayerCalibStats(
        n_tokens=n_tokens,
        n_experts=E,
        selection_count=selection_count.cpu(),
        prob_sum_all=prob_sum_all.cpu(),
        prob_sum_selected=prob_sum_selected.cpu(),
        output_norm_sq_sum=output_norm_sq_sum.cpu(),
        output_norm_sq_count=output_norm_sq_count.cpu(),
        gram_matrix=output_mean_gram,
        gram_count=gram_count,
    )


def calibrate(
    model: Any,
    moe_info: MoEModelInfo,
    tokenizer: Any,
    texts: list[str],
    max_length: int = 2048,
    batch_size: int = 4,
    compute_gram: bool = True,
    layers: list[int] | None = None,
) -> dict[int, LayerCalibStats]:
    """Run calibration over the model and collect per-layer statistics.

    Args:
        model: HuggingFace model.
        moe_info: extracted MoE structure.
        tokenizer: tokenizer for the model.
        texts: calibration texts.
        max_length: max sequence length for tokenization.
        batch_size: number of sequences per forward pass.
        compute_gram: whether to compute the full Gram matrix (expensive).
        layers: which MoE layer indices to calibrate (None = all).

    Returns:
        Dict mapping layer index to calibration stats.
    """
    target_layers = {h.layer_idx: h for h in moe_info.layers}
    if layers is not None:
        target_layers = {k: v for k, v in target_layers.items() if k in layers}

    captured_inputs: dict[int, list[Tensor]] = {idx: [] for idx in target_layers}
    hooks = []

    def _make_hook(layer_idx: int):
        def hook_fn(module, args, kwargs=None):
            inp = args[0] if args else (kwargs or {}).get("hidden_states")
            if inp is not None:
                captured_inputs[layer_idx].append(inp.detach().cpu())
        return hook_fn

    inner = getattr(model, "model", getattr(model, "transformer", model))
    layer_modules = list(getattr(inner, "layers", getattr(inner, "h", [])))

    for layer_idx, handle in target_layers.items():
        layer_mod = layer_modules[layer_idx]
        h = layer_mod.register_forward_pre_hook(_make_hook(layer_idx))
        hooks.append(h)

    try:
        for i in tqdm(range(0, len(texts), batch_size), desc="Calibration forward"):
            batch_texts = texts[i : i + batch_size]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            model(**inputs)
    finally:
        for h in hooks:
            h.remove()

    results: dict[int, LayerCalibStats] = {}
    for layer_idx, handle in tqdm(target_layers.items(), desc="Computing layer stats"):
        batches = captured_inputs[layer_idx]
        device_batches = [b.to(next(model.parameters()).device) for b in batches]
        results[layer_idx] = _collect_layer_stats(handle, device_batches, compute_gram=compute_gram)
        del captured_inputs[layer_idx]
        del device_batches

    return results
