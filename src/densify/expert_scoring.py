"""Expert importance scoring methods from the KRAFTON MoE-to-dense paper.

Seven scoring methods spanning three families:
  Frequency-based: SF, PP, PS
  Conditional:     CP, ACP
  D-Optimal:       DO-CP, DO-ACP
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LayerCalibStats:
    """Aggregated calibration statistics for one MoE layer.

    All tensors are on CPU. Counts are integers stored as float for division.
    """

    n_tokens: int
    n_experts: int
    selection_count: Tensor       # (E,) how many tokens selected each expert
    prob_sum_all: Tensor          # (E,) sum of softmax prob over ALL tokens
    prob_sum_selected: Tensor     # (E,) sum of softmax prob when selected
    output_norm_sq_sum: Tensor    # (E,) sum of ||f_e(t)||^2 over tokens where e ran
    output_norm_sq_count: Tensor  # (E,) count of tokens used for norm estimate
    gram_matrix: Tensor           # (E, E) accumulated <f_i, f_j> pairwise
    gram_count: int               # tokens used for Gram computation


def selection_frequency(stats: LayerCalibStats) -> Tensor:
    """SF: fraction of tokens that selected each expert."""
    return stats.selection_count.float() / max(stats.n_tokens, 1)


def pre_selection_probability(stats: LayerCalibStats) -> Tensor:
    """PP: average softmax probability over all tokens."""
    return stats.prob_sum_all / max(stats.n_tokens, 1)


def post_selection_probability(stats: LayerCalibStats) -> Tensor:
    """PS: average softmax probability counting zero when not selected."""
    return stats.prob_sum_selected / max(stats.n_tokens, 1)


def conditional_probability(stats: LayerCalibStats) -> Tensor:
    """CP: average softmax probability conditioned on being selected."""
    denom = stats.selection_count.float().clamp(min=1)
    return stats.prob_sum_selected / denom


def _mean_output_norm(stats: LayerCalibStats) -> Tensor:
    """sqrt(E[||f_e||^2]) estimated from tokens where each expert ran."""
    denom = stats.output_norm_sq_count.float().clamp(min=1)
    mean_sq = stats.output_norm_sq_sum / denom
    return mean_sq.clamp(min=0).sqrt()


def activation_weighted_conditional_probability(stats: LayerCalibStats) -> Tensor:
    """ACP: CP * sqrt(E[||f_e||^2])."""
    cp = conditional_probability(stats)
    norm = _mean_output_norm(stats)
    return cp * norm


SCORE_FUNCTIONS = {
    "sf": selection_frequency,
    "pp": pre_selection_probability,
    "ps": post_selection_probability,
    "cp": conditional_probability,
    "acp": activation_weighted_conditional_probability,
}


def score_experts(stats: LayerCalibStats, method: str) -> Tensor:
    """Compute per-expert importance scores.

    For 'do_cp' and 'do_acp', returns the base score; D-optimal selection
    is handled separately in expert_selection.py.
    """
    base = method.removeprefix("do_")
    fn = SCORE_FUNCTIONS.get(base)
    if fn is None:
        raise ValueError(f"Unknown scoring method {method!r}; expected one of {list(SCORE_FUNCTIONS)}")
    return fn(stats)
