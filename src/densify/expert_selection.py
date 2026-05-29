"""Expert subset selection including greedy D-Optimal (Algorithm 2 from the paper).

Given per-expert importance scores and the expert-output Gram matrix, select
the top-K experts.  For independent scoring (SF/PP/PS/CP/ACP) this is plain
top-K.  For D-Optimal variants (DO-CP, DO-ACP) this maximises the
log-determinant of the importance-weighted kernel submatrix via greedy Schur
complement evaluations.
"""

from __future__ import annotations

import torch
from torch import Tensor


def top_k_by_score(scores: Tensor, K: int) -> list[int]:
    """Select the K experts with the highest scores."""
    _, indices = scores.topk(K)
    return indices.tolist()


def _build_importance_kernel(
    base_scores: Tensor,
    gram: Tensor,
    lambda_reg: float,
) -> Tensor:
    """Build the importance-weighted kernel K_ij = sqrt(I_i I_j) * G_ij."""
    sqrt_I = base_scores.sqrt()
    K = torch.outer(sqrt_I, sqrt_I) * gram
    K += lambda_reg * torch.eye(K.shape[0], device=K.device, dtype=K.dtype)
    return K


def greedy_d_optimal(
    base_scores: Tensor,
    gram: Tensor,
    K: int,
) -> list[int]:
    """Greedy D-Optimal expert selection (Algorithm 2).

    Selects K experts that maximise log det(K_S + lambda_reg I) where K is the
    importance-weighted Gram matrix.

    Args:
        base_scores: per-expert importance (CP or ACP), shape (E,).
        gram: E×E Gram matrix G_ij = E_t[<f_i, f_j>].
        K: number of experts to select.

    Returns:
        Ordered list of selected expert indices.
    """
    E = base_scores.shape[0]
    device = base_scores.device
    dtype = base_scores.dtype

    sqrt_I = base_scores.float().sqrt()
    G = gram.float()
    kernel = torch.outer(sqrt_I, sqrt_I) * G

    diag = kernel.diag()
    lambda_reg = diag.sum().item() / (K * E) if E > 0 else 1.0

    selected: list[int] = []
    remaining = set(range(E))

    A_inv: Tensor | None = None

    for step in range(K):
        if step == 0:
            gains = (diag + lambda_reg).log()
        else:
            S = torch.tensor(selected, device=device)
            A = kernel[S][:, S] + lambda_reg * torch.eye(len(S), device=device, dtype=torch.float32)
            A_inv = torch.linalg.inv(A)

            gains = torch.full((E,), float("-inf"), device=device)
            for e in remaining:
                k_eS = kernel[e, S].unsqueeze(0)       # (1, |S|)
                k_Se = kernel[S, e].unsqueeze(1)       # (|S|, 1)
                schur = kernel[e, e] + lambda_reg - (k_eS @ A_inv @ k_Se).squeeze()
                gains[e] = schur.clamp(min=1e-30).log()

        best = gains.argmax().item()
        selected.append(best)
        remaining.discard(best)

    return selected


def select_experts(
    scores: Tensor,
    gram: Tensor | None,
    K: int,
    method: str,
) -> list[int]:
    """Select K experts using the given scoring method.

    Args:
        scores: base importance scores, shape (E,).
        gram: expert-output Gram matrix, shape (E, E). Required for DO methods.
        K: number of experts to retain.
        method: scoring method name (sf, pp, ps, cp, acp, do_cp, do_acp).

    Returns:
        Ordered list of K selected expert indices.
    """
    if method.startswith("do_"):
        if gram is None:
            raise ValueError(f"Gram matrix required for D-Optimal method {method!r}")
        return greedy_d_optimal(scores, gram, K)
    return top_k_by_score(scores, K)
