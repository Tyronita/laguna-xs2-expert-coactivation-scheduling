"""MoE-to-dense conversion pipeline (Algorithm 1 from the paper).

End-to-end: score experts → select top-K → group into k slots →
merge within groups → concatenate into dense FFN → scale down-projections.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from densify.expert_scoring import LayerCalibStats, score_experts
from densify.expert_selection import select_experts
from densify.grouping import group_experts
from densify.moe_extract import MoELayerHandle, MoEModelInfo


@dataclass
class DenseFFNWeights:
    """Weights for a single converted dense SwiGLU FFN layer."""
    gate_proj: Tensor  # (d_dense, d_model)
    up_proj: Tensor    # (d_dense, d_model)
    down_proj: Tensor  # (d_model, d_dense)


@dataclass
class ConversionConfig:
    """Configuration for MoE-to-dense conversion."""
    scoring_method: str = "do_acp"
    K: int | None = None        # experts to select; None means K=k (pure pruning)
    grouping_method: str = "round_robin"
    scaling_method: str = "uniform"  # "uniform" or "proportional"


def _merge_group(
    group: list[int],
    handle: MoELayerHandle,
    scores: Tensor,
) -> dict[str, Tensor]:
    """Merge experts within a group via score-weighted averaging (Eq. 1)."""
    if len(group) == 1:
        return handle.experts[group[0]].weight_dict()

    total_score = sum(scores[e].item() for e in group)
    if total_score <= 0:
        total_score = 1.0

    gate = torch.zeros_like(handle.experts[group[0]].gate_proj.weight.data)
    up = torch.zeros_like(handle.experts[group[0]].up_proj.weight.data)
    down = torch.zeros_like(handle.experts[group[0]].down_proj.weight.data)

    for e in group:
        w = scores[e].item() / total_score
        wd = handle.experts[e].weight_dict()
        gate += w * wd["gate_proj"]
        up += w * wd["up_proj"]
        down += w * wd["down_proj"]

    return {"gate_proj": gate, "up_proj": up, "down_proj": down}


def _compute_scale(
    group_idx: int,
    groups: list[list[int]],
    scores: Tensor,
    method: str,
    k: int,
) -> float:
    """Compute down-projection scaling factor alpha_g."""
    if method == "uniform":
        return 1.0 / k
    if method == "proportional":
        total = sum(scores[e].item() for g in groups for e in g)
        if total <= 0:
            return 1.0 / k
        group_score = sum(scores[e].item() for e in groups[group_idx])
        return group_score / total
    raise ValueError(f"Unknown scaling method: {method!r}")


def convert_layer(
    handle: MoELayerHandle,
    stats: LayerCalibStats,
    cfg: ConversionConfig,
) -> DenseFFNWeights:
    """Convert one MoE layer to a dense FFN (Algorithm 1).

    Args:
        handle: MoE layer structural info with live module references.
        stats: calibration statistics for this layer.
        cfg: conversion configuration.

    Returns:
        Dense FFN weight matrices ready for module construction.
    """
    k = handle.top_k
    K = cfg.K if cfg.K is not None else k

    scores = score_experts(stats, cfg.scoring_method)

    gram = stats.gram_matrix if cfg.scoring_method.startswith("do_") else None
    selected = select_experts(scores, gram, K, cfg.scoring_method)

    router_weight = None
    if hasattr(handle.router, "weight"):
        router_weight = handle.router.weight.data

    expert_weights = None
    if cfg.grouping_method == "weight_cluster":
        expert_weights = [e.weight_dict() for e in handle.experts]

    groups = group_experts(
        selected=selected,
        k=k,
        method=cfg.grouping_method,
        scores=scores,
        expert_weights=expert_weights,
        router_weight=router_weight,
        gram=stats.gram_matrix,
    )

    merged: list[dict[str, Tensor]] = []
    for g in groups:
        merged.append(_merge_group(g, handle, scores))

    for g_idx, m in enumerate(merged):
        alpha = _compute_scale(g_idx, groups, scores, cfg.scaling_method, k)
        m["down_proj"] = m["down_proj"] * alpha

    d_expert = handle.d_expert
    d_model = handle.d_model
    d_dense = k * d_expert

    gate_concat = torch.cat([m["gate_proj"] for m in merged], dim=0)
    up_concat = torch.cat([m["up_proj"] for m in merged], dim=0)
    down_concat = torch.cat([m["down_proj"] for m in merged], dim=1)

    assert gate_concat.shape == (d_dense, d_model)
    assert up_concat.shape == (d_dense, d_model)
    assert down_concat.shape == (d_model, d_dense)

    return DenseFFNWeights(gate_proj=gate_concat, up_proj=up_concat, down_proj=down_concat)


class DenseSwiGLU(nn.Module):
    """Standard SwiGLU FFN matching the structure of concatenated experts."""

    def __init__(self, d_model: int, d_intermediate: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_intermediate, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(d_model, d_intermediate, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(d_intermediate, d_model, bias=False, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    @classmethod
    def from_weights(cls, weights: DenseFFNWeights) -> DenseSwiGLU:
        d_intermediate, d_model = weights.gate_proj.shape
        dtype = weights.gate_proj.dtype
        m = cls(d_model, d_intermediate, dtype=dtype)
        m.gate_proj.weight.data.copy_(weights.gate_proj)
        m.up_proj.weight.data.copy_(weights.up_proj)
        m.down_proj.weight.data.copy_(weights.down_proj)
        return m


def _build_shared_dense(
    handle: MoELayerHandle,
    dense_weights: DenseFFNWeights,
) -> DenseFFNWeights:
    """Integrate a shared expert by extending the dense FFN width."""
    se = handle.shared_expert
    if se is None:
        return dense_weights

    sw = se.weight_dict()
    return DenseFFNWeights(
        gate_proj=torch.cat([dense_weights.gate_proj, sw["gate_proj"]], dim=0),
        up_proj=torch.cat([dense_weights.up_proj, sw["up_proj"]], dim=0),
        down_proj=torch.cat([dense_weights.down_proj, sw["down_proj"]], dim=1),
    )


def convert_model(
    model: nn.Module,
    moe_info: MoEModelInfo,
    calib_stats: dict[int, LayerCalibStats],
    cfg: ConversionConfig,
    include_shared_expert: bool = True,
) -> nn.Module:
    """Convert an MoE model to a fully dense model in-place.

    Replaces each MoE block with a DenseSwiGLU module. Attention layers,
    embeddings, and layer norms are left unchanged.

    Args:
        model: the MoE model (modified in-place).
        moe_info: extracted MoE structure.
        calib_stats: per-layer calibration statistics.
        cfg: conversion configuration.
        include_shared_expert: whether to fold shared experts into the dense FFN.

    Returns:
        The modified model (same object, returned for convenience).
    """
    inner = getattr(model, "model", getattr(model, "transformer", model))
    layer_modules = list(getattr(inner, "layers", getattr(inner, "h", [])))

    for handle in moe_info.layers:
        idx = handle.layer_idx
        if idx not in calib_stats:
            continue

        dense_weights = convert_layer(handle, calib_stats[idx], cfg)

        if include_shared_expert and handle.shared_expert is not None:
            dense_weights = _build_shared_dense(handle, dense_weights)

        dense_module = DenseSwiGLU.from_weights(dense_weights)

        layer = layer_modules[idx]
        for attr in ("mlp", "feed_forward", "block_sparse_moe"):
            if hasattr(layer, attr):
                setattr(layer, attr, dense_module)
                break

    return model
