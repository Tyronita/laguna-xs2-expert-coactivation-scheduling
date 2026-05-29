"""Expert grouping strategies.

After selecting K experts, assign them to k groups for merging.  When K == k
(the paper's recommended setting), every group has exactly one expert and
grouping is a no-op.
"""

from __future__ import annotations

import torch
from torch import Tensor


def round_robin(selected: list[int], scores: Tensor, k: int) -> list[list[int]]:
    """Score-sorted round-robin assignment (RR).

    Experts sorted by descending score are dealt cyclically across k groups,
    producing balanced groups by construction.
    """
    ordered = sorted(selected, key=lambda e: -scores[e].item())
    groups: list[list[int]] = [[] for _ in range(k)]
    for i, e in enumerate(ordered):
        groups[i % k].append(e)
    return groups


def weight_clustering(
    selected: list[int],
    expert_weights: list[dict[str, Tensor]],
    k: int,
) -> list[list[int]]:
    """Agglomerative clustering on concatenated flattened weight matrices (WC)."""
    vecs = []
    for e in selected:
        w = expert_weights[e]
        flat = torch.cat([w["gate_proj"].flatten(), w["up_proj"].flatten(), w["down_proj"].flatten()])
        vecs.append(flat)
    vecs_t = torch.stack(vecs).float()
    norms = vecs_t.norm(dim=1, keepdim=True).clamp(min=1e-8)
    vecs_t = vecs_t / norms
    return _agglomerative(selected, vecs_t, k)


def router_clustering(
    selected: list[int],
    router_weight: Tensor,
    k: int,
) -> list[list[int]]:
    """Agglomerative clustering on router gate weight vectors (RC)."""
    vecs = router_weight[selected].float()
    norms = vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
    vecs = vecs / norms
    return _agglomerative(selected, vecs, k)


def anchor_based(
    selected: list[int],
    scores: Tensor,
    router_weight: Tensor,
    k: int,
) -> list[list[int]]:
    """Anchor-based assignment (AB).

    The k highest-scoring selected experts are anchors; remaining experts join
    the anchor with highest router-vector cosine similarity.
    """
    ordered = sorted(selected, key=lambda e: -scores[e].item())
    anchors = ordered[:k]
    rest = ordered[k:]

    groups: list[list[int]] = [[a] for a in anchors]
    if not rest:
        return groups

    anchor_vecs = router_weight[anchors].float()
    anchor_norms = anchor_vecs.norm(dim=1, keepdim=True).clamp(min=1e-8)
    anchor_vecs = anchor_vecs / anchor_norms

    for e in rest:
        ev = router_weight[e].float()
        ev = ev / ev.norm().clamp(min=1e-8)
        sims = anchor_vecs @ ev
        best_g = sims.argmax().item()
        groups[best_g].append(e)
    return groups


def output_clustering(
    selected: list[int],
    gram: Tensor,
    k: int,
) -> list[list[int]]:
    """Average-linkage agglomerative clustering on output cosine dissimilarity (OC)."""
    sub_gram = gram[selected][:, selected].float()
    diag = sub_gram.diag().clamp(min=1e-12)
    norms = diag.sqrt()
    cos_sim = sub_gram / torch.outer(norms, norms)
    cos_sim.clamp_(-1, 1)
    dissim = 1.0 - cos_sim
    return _agglomerative(selected, None, k, precomputed_dissim=dissim)


def _agglomerative(
    selected: list[int],
    vecs: Tensor | None,
    k: int,
    precomputed_dissim: Tensor | None = None,
) -> list[list[int]]:
    """Average-linkage agglomerative clustering down to k clusters."""
    n = len(selected)
    if n <= k:
        return [[e] for e in selected]

    if precomputed_dissim is not None:
        dist = precomputed_dissim.clone()
    else:
        assert vecs is not None
        cos_sim = vecs @ vecs.T
        dist = 1.0 - cos_sim

    clusters: list[list[int]] = [[i] for i in range(n)]
    active = set(range(n))
    link = torch.zeros(n, n)
    for i in range(n):
        for j in range(n):
            link[i, j] = dist[i, j]

    while len(active) > k:
        best_d = float("inf")
        best_pair = (-1, -1)
        active_list = sorted(active)
        for idx_a, a in enumerate(active_list):
            for b in active_list[idx_a + 1 :]:
                sa, sb = len(clusters[a]), len(clusters[b])
                d = link[a, b].item() / (sa * sb) if sa * sb > 0 else float("inf")
                if d < best_d:
                    best_d = d
                    best_pair = (a, b)

        a, b = best_pair
        clusters[a].extend(clusters[b])
        for c in active:
            if c != a and c != b:
                link[a, c] = link[a, c] + link[b, c]
                link[c, a] = link[a, c]
        active.discard(b)

    groups: list[list[int]] = []
    for c in sorted(active):
        groups.append([selected[i] for i in clusters[c]])
    return groups


def group_experts(
    selected: list[int],
    k: int,
    method: str,
    scores: Tensor | None = None,
    expert_weights: list[dict[str, Tensor]] | None = None,
    router_weight: Tensor | None = None,
    gram: Tensor | None = None,
) -> list[list[int]]:
    """Dispatch to the chosen grouping strategy.

    When K == k (pure pruning), returns one expert per group regardless of method.
    """
    K = len(selected)
    if K == k:
        return [[e] for e in selected]

    if method == "round_robin":
        assert scores is not None
        return round_robin(selected, scores, k)
    if method == "weight_cluster":
        assert expert_weights is not None
        return weight_clustering(selected, expert_weights, k)
    if method == "router_cluster":
        assert router_weight is not None
        return router_clustering(selected, router_weight, k)
    if method == "anchor":
        assert scores is not None and router_weight is not None
        return anchor_based(selected, scores, router_weight, k)
    if method == "output_cluster":
        assert gram is not None
        return output_clustering(selected, gram, k)
    raise ValueError(f"Unknown grouping method: {method!r}")
