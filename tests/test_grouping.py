"""Tests for expert grouping strategies."""

import torch
import pytest

from densify.grouping import round_robin, group_experts


def test_round_robin_balanced():
    selected = list(range(8))
    scores = torch.arange(8, 0, -1, dtype=torch.float)
    groups = round_robin(selected, scores, 4)
    assert len(groups) == 4
    for g in groups:
        assert len(g) == 2


def test_round_robin_score_order():
    """Highest-scoring experts should be spread across groups."""
    selected = [0, 1, 2, 3, 4, 5, 6, 7]
    scores = torch.tensor([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0])
    groups = round_robin(selected, scores, 4)
    first_in_each = [g[0] for g in groups]
    assert set(first_in_each) == {0, 1, 2, 3}


def test_group_experts_pure_pruning():
    """When K == k, each group has exactly one expert."""
    selected = [5, 2, 7, 1]
    k = 4
    scores = torch.ones(10)
    groups = group_experts(selected, k, "round_robin", scores=scores)
    assert len(groups) == 4
    for g in groups:
        assert len(g) == 1
    flat = [e for g in groups for e in g]
    assert set(flat) == set(selected)


def test_group_experts_unknown_raises():
    with pytest.raises(ValueError, match="Unknown grouping"):
        group_experts([0, 1], 1, "bogus", scores=torch.ones(2))
