"""Extract MoE structure from HuggingFace transformer models.

Supports common MoE patterns (Qwen3, DeepSeek-V2, Mixtral, Laguna) by
probing module names and shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class ExpertHandle:
    """Reference to a single expert's projection layers within the model."""
    index: int
    module: nn.Module
    gate_attr: str
    up_attr: str
    down_attr: str

    @property
    def gate_proj(self) -> nn.Linear:
        return getattr(self.module, self.gate_attr)

    @property
    def up_proj(self) -> nn.Linear:
        return getattr(self.module, self.up_attr)

    @property
    def down_proj(self) -> nn.Linear:
        return getattr(self.module, self.down_attr)

    def weight_dict(self) -> dict[str, Tensor]:
        return {
            "gate_proj": self.gate_proj.weight.data,
            "up_proj": self.up_proj.weight.data,
            "down_proj": self.down_proj.weight.data,
        }

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        gate_out = self.gate_proj(x)
        up_out = self.up_proj(x)
        return self.down_proj(torch.nn.functional.silu(gate_out) * up_out)


@dataclass
class MoELayerHandle:
    """Everything needed to work with one MoE layer."""
    layer_idx: int
    moe_module: nn.Module
    router: nn.Module
    experts: list[ExpertHandle]
    shared_expert: ExpertHandle | None
    n_experts: int
    top_k: int
    d_expert: int
    d_model: int
    renormalize: bool = True


@dataclass
class MoEModelInfo:
    """Summary of the full model's MoE structure."""
    layers: list[MoELayerHandle] = field(default_factory=list)
    dense_layer_indices: list[int] = field(default_factory=list)
    n_layers: int = 0
    d_model: int = 0
    vocab_size: int = 0


def _detect_proj_attrs(expert: nn.Module) -> tuple[str, str, str]:
    """Detect which attribute names the expert uses for gate/up/down."""
    if hasattr(expert, "gate_proj"):
        return "gate_proj", "up_proj", "down_proj"
    if hasattr(expert, "w1"):
        return "w1", "w3", "w2"
    raise ValueError(f"Cannot detect projection attributes on {type(expert).__name__}")


def _wrap_expert(idx: int, module: nn.Module) -> ExpertHandle:
    gate, up, down = _detect_proj_attrs(module)
    return ExpertHandle(index=idx, module=module, gate_attr=gate, up_attr=up, down_attr=down)


def _find_attr(module: nn.Module, *names: str) -> Any | None:
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    return None


def _read_config_int(config: Any, *keys: str, default: int = 0) -> int:
    for k in keys:
        v = getattr(config, k, None)
        if v is not None:
            return int(v)
    return default


def extract_moe_info(model: nn.Module) -> MoEModelInfo:
    """Probe a HuggingFace model and return its MoE structure."""
    config = getattr(model, "config", None)
    inner = _find_attr(model, "model", "transformer", "gpt_neox")
    if inner is None:
        inner = model
    layers_module = _find_attr(inner, "layers", "h", "blocks")
    if layers_module is None:
        raise ValueError("Cannot find transformer layers")

    all_layers = list(layers_module)
    d_model = _read_config_int(config, "hidden_size", "d_model", default=0)
    vocab_size = _read_config_int(config, "vocab_size", default=0)
    top_k = _read_config_int(
        config,
        "num_experts_per_tok",
        "num_selected_experts",
        "num_experts_per_token",
        default=0,
    )
    renormalize = bool(getattr(config, "norm_topk_prob", True))

    info = MoEModelInfo(n_layers=len(all_layers), d_model=d_model, vocab_size=vocab_size)

    for idx, layer in enumerate(all_layers):
        mlp = _find_attr(layer, "mlp", "feed_forward", "block_sparse_moe")
        if mlp is None:
            info.dense_layer_indices.append(idx)
            continue

        expert_list = _find_attr(mlp, "experts")
        if expert_list is None:
            bsm = _find_attr(mlp, "block_sparse_moe")
            if bsm is not None:
                expert_list = _find_attr(bsm, "experts")
                mlp = bsm

        if expert_list is None or len(list(expert_list)) == 0:
            info.dense_layer_indices.append(idx)
            continue

        experts_wrapped = [_wrap_expert(i, e) for i, e in enumerate(expert_list)]
        n_experts = len(experts_wrapped)

        router = _find_attr(mlp, "gate", "router", "gate_proj")

        shared_mod = _find_attr(mlp, "shared_expert", "shared_experts")
        shared = _wrap_expert(-1, shared_mod) if shared_mod is not None else None

        first_expert = experts_wrapped[0]
        d_expert = first_expert.gate_proj.weight.shape[0]
        if d_model == 0:
            d_model = first_expert.gate_proj.weight.shape[1]
            info.d_model = d_model

        layer_top_k = top_k or (config and _read_config_int(config, "num_experts_per_tok")) or 1

        info.layers.append(
            MoELayerHandle(
                layer_idx=idx,
                moe_module=mlp,
                router=router,
                experts=experts_wrapped,
                shared_expert=shared,
                n_experts=n_experts,
                top_k=layer_top_k,
                d_expert=d_expert,
                d_model=d_model,
                renormalize=renormalize,
            )
        )

    return info
