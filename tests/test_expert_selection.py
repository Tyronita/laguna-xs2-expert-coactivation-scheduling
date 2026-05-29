"""Tests for expert selection including D-Optimal greedy algorithm."""

import torch
import pytest

from densify.expert_selection import top_k_by_score, greedy_d_optimal, select_experts


def test_top_k_basic():
    scores = torch.tensor([0.1, 0.5, 0.3, 0.9, 0.2])
    selected = top_k_by_score(scores, 3)
    assert len(selected) == 3
    assert 3 in selected  # highest score
    assert 1 in selected  # second highest
    assert 2 in selected  # third highest


def test_top_k_returns_correct_count():
    scores = torch.rand(128)
    for K in [1, 4, 8, 16, 64]:
        selected = top_k_by_score(scores, K)
        assert len(selected) == K


def test_d_optimal_selects_diverse_experts():
    """D-Optimal should prefer diverse experts over redundant high-scoring ones.

    This tests the failure case from Theorem 3.1: when several experts are
    near-duplicates, independent scoring wastes capacity selecting all of them.
    """
    E = 8
    K = 4

    scores = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5])

    gram = torch.zeros(E, E)
    for i in range(4):
        for j in range(4):
            gram[i, j] = 1.0
    for i in range(4, 8):
        gram[i, i] = 1.0

    top_k = top_k_by_score(scores, K)
    assert set(top_k) == {0, 1, 2, 3}

    do_selected = greedy_d_optimal(scores, gram, K)
    assert len(do_selected) == K
    diverse_count = sum(1 for e in do_selected if e >= 4)
    assert diverse_count >= 2


def test_d_optimal_returns_correct_count():
    E = 32
    scores = torch.rand(E)
    gram = torch.eye(E) + torch.rand(E, E) * 0.1
    gram = (gram + gram.T) / 2

    for K in [1, 4, 8, 16]:
        selected = greedy_d_optimal(scores, gram, K)
        assert len(selected) == K
        assert len(set(selected)) == K


def test_d_optimal_no_duplicates():
    E = 16
    scores = torch.ones(E)
    gram = torch.eye(E)
    selected = greedy_d_optimal(scores, gram, 8)
    assert len(set(selected)) == 8


def test_select_experts_dispatches():
    E = 16
    scores = torch.rand(E)
    gram = torch.eye(E)

    for method in ("sf", "cp", "acp"):
        sel = select_experts(scores, None, 4, method)
        assert len(sel) == 4

    for method in ("do_cp", "do_acp"):
        sel = select_experts(scores, gram, 4, method)
        assert len(sel) == 4


def test_select_experts_do_requires_gram():
    scores = torch.rand(8)
    with pytest.raises(ValueError, match="Gram matrix required"):
        select_experts(scores, None, 4, "do_acp")
