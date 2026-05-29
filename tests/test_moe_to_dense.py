"""Tests for MoE-to-dense conversion pipeline."""

import torch
import torch.nn as nn
import pytest

from densify.expert_scoring import LayerCalibStats
from densify.moe_extract import ExpertHandle, MoELayerHandle
from densify.moe_to_dense import (
    ConversionConfig,
    DenseSwiGLU,
    DenseFFNWeights,
    convert_layer,
)


class FakeExpert(nn.Module):
    def __init__(self, d_model: int, d_expert: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_expert, bias=False)
        self.up_proj = nn.Linear(d_model, d_expert, bias=False)
        self.down_proj = nn.Linear(d_expert, d_model, bias=False)


def _make_handle(E: int = 8, k: int = 4, d_model: int = 64, d_expert: int = 32) -> MoELayerHandle:
    experts = []
    for i in range(E):
        mod = FakeExpert(d_model, d_expert)
        experts.append(ExpertHandle(i, mod, "gate_proj", "up_proj", "down_proj"))

    router = nn.Linear(d_model, E, bias=False)

    return MoELayerHandle(
        layer_idx=0,
        moe_module=nn.Identity(),
        router=router,
        experts=experts,
        shared_expert=None,
        n_experts=E,
        top_k=k,
        d_expert=d_expert,
        d_model=d_model,
    )


def _make_stats(E: int = 8) -> LayerCalibStats:
    gram = torch.eye(E) * 2.0 + torch.rand(E, E) * 0.1
    gram = (gram + gram.T) / 2
    return LayerCalibStats(
        n_tokens=1000,
        n_experts=E,
        selection_count=torch.rand(E) * 100 + 1,
        prob_sum_all=torch.rand(E),
        prob_sum_selected=torch.rand(E) * 0.5,
        output_norm_sq_sum=torch.rand(E) * 10,
        output_norm_sq_count=torch.rand(E) * 100 + 1,
        gram_matrix=gram,
        gram_count=1000,
    )


def test_convert_layer_shape():
    E, k, d_model, d_expert = 8, 4, 64, 32
    handle = _make_handle(E, k, d_model, d_expert)
    stats = _make_stats(E)

    cfg = ConversionConfig(scoring_method="acp", K=None, grouping_method="round_robin")
    result = convert_layer(handle, stats, cfg)

    d_dense = k * d_expert
    assert result.gate_proj.shape == (d_dense, d_model)
    assert result.up_proj.shape == (d_dense, d_model)
    assert result.down_proj.shape == (d_model, d_dense)


def test_convert_layer_pure_pruning():
    """When K=k, no merging occurs and grouping is irrelevant."""
    E, k, d_model, d_expert = 16, 4, 64, 32
    handle = _make_handle(E, k, d_model, d_expert)
    stats = _make_stats(E)

    cfg = ConversionConfig(scoring_method="cp", K=None)
    result = convert_layer(handle, stats, cfg)

    d_dense = k * d_expert
    assert result.gate_proj.shape == (d_dense, d_model)


def test_convert_layer_with_merging():
    """When K > k, experts are merged within groups."""
    E, k, d_model, d_expert = 16, 4, 64, 32
    handle = _make_handle(E, k, d_model, d_expert)
    stats = _make_stats(E)

    cfg = ConversionConfig(scoring_method="acp", K=8, grouping_method="round_robin")
    result = convert_layer(handle, stats, cfg)

    d_dense = k * d_expert
    assert result.gate_proj.shape == (d_dense, d_model)


def test_convert_layer_do_acp():
    E, k, d_model, d_expert = 16, 4, 64, 32
    handle = _make_handle(E, k, d_model, d_expert)
    stats = _make_stats(E)

    cfg = ConversionConfig(scoring_method="do_acp", K=None)
    result = convert_layer(handle, stats, cfg)
    assert result.gate_proj.shape == (k * d_expert, d_model)


def test_dense_swiglu_from_weights():
    d_model, d_dense = 64, 128
    weights = DenseFFNWeights(
        gate_proj=torch.randn(d_dense, d_model),
        up_proj=torch.randn(d_dense, d_model),
        down_proj=torch.randn(d_model, d_dense),
    )
    module = DenseSwiGLU.from_weights(weights)
    assert module.gate_proj.weight.shape == (d_dense, d_model)

    x = torch.randn(2, 10, d_model)
    y = module(x)
    assert y.shape == (2, 10, d_model)


def test_dense_swiglu_forward_deterministic():
    d_model, d_dense = 32, 64
    m = DenseSwiGLU(d_model, d_dense, dtype=torch.float32)
    x = torch.randn(1, 5, d_model)
    y1 = m(x)
    y2 = m(x)
    torch.testing.assert_close(y1, y2)


def test_uniform_vs_proportional_scaling():
    E, k, d_model, d_expert = 8, 4, 64, 32
    handle = _make_handle(E, k, d_model, d_expert)
    stats = _make_stats(E)

    cfg_u = ConversionConfig(scoring_method="acp", scaling_method="uniform")
    cfg_p = ConversionConfig(scoring_method="acp", scaling_method="proportional")

    r_u = convert_layer(handle, stats, cfg_u)
    r_p = convert_layer(handle, stats, cfg_p)

    assert not torch.allclose(r_u.down_proj, r_p.down_proj)
