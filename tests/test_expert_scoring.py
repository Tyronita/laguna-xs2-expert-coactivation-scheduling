"""Tests for expert scoring methods."""

import torch
import pytest

from densify.expert_scoring import (
    LayerCalibStats,
    selection_frequency,
    pre_selection_probability,
    post_selection_probability,
    conditional_probability,
    activation_weighted_conditional_probability,
    score_experts,
)


def _make_stats(n_tokens=100, n_experts=8) -> LayerCalibStats:
    """Create synthetic calibration stats for testing."""
    sel_count = torch.arange(1, n_experts + 1, dtype=torch.float)
    prob_all = torch.rand(n_experts)
    prob_sel = prob_all * 0.5
    norm_sq = torch.rand(n_experts) * 10
    norm_count = sel_count.clone()

    gram = torch.eye(n_experts) * 2.0
    gram += torch.rand(n_experts, n_experts) * 0.1
    gram = (gram + gram.T) / 2

    return LayerCalibStats(
        n_tokens=n_tokens,
        n_experts=n_experts,
        selection_count=sel_count,
        prob_sum_all=prob_all,
        prob_sum_selected=prob_sel,
        output_norm_sq_sum=norm_sq,
        output_norm_sq_count=norm_count,
        gram_matrix=gram,
        gram_count=n_tokens,
    )


def test_sf_shape_and_range():
    stats = _make_stats()
    sf = selection_frequency(stats)
    assert sf.shape == (stats.n_experts,)
    assert (sf >= 0).all()
    assert (sf <= 1).all()


def test_pp_shape():
    stats = _make_stats()
    pp = pre_selection_probability(stats)
    assert pp.shape == (stats.n_experts,)


def test_ps_equals_sf_times_cp():
    """PS decomposes as SF * CP (noted in Appendix C)."""
    stats = _make_stats()
    ps = post_selection_probability(stats)
    sf = selection_frequency(stats)
    cp = conditional_probability(stats)
    torch.testing.assert_close(ps, sf * cp, atol=1e-6, rtol=1e-5)


def test_cp_not_diluted_by_frequency():
    """CP should favor experts with high confidence, not high frequency."""
    stats = LayerCalibStats(
        n_tokens=100,
        n_experts=2,
        selection_count=torch.tensor([50.0, 5.0]),
        prob_sum_all=torch.tensor([40.0, 10.0]),
        prob_sum_selected=torch.tensor([40.0, 4.5]),
        output_norm_sq_sum=torch.tensor([100.0, 50.0]),
        output_norm_sq_count=torch.tensor([50.0, 5.0]),
        gram_matrix=torch.eye(2),
        gram_count=100,
    )
    cp = conditional_probability(stats)
    assert cp[0] == pytest.approx(40.0 / 50.0)
    assert cp[1] == pytest.approx(4.5 / 5.0)
    assert cp[1] > cp[0]


def test_acp_incorporates_norm():
    stats = _make_stats()
    cp = conditional_probability(stats)
    acp = activation_weighted_conditional_probability(stats)
    assert not torch.allclose(acp, cp)
    assert (acp >= 0).all()


def test_score_experts_dispatch():
    stats = _make_stats()
    for method in ("sf", "pp", "ps", "cp", "acp"):
        s = score_experts(stats, method)
        assert s.shape == (stats.n_experts,)


def test_score_experts_do_prefix_returns_base():
    stats = _make_stats()
    s_acp = score_experts(stats, "acp")
    s_do_acp = score_experts(stats, "do_acp")
    torch.testing.assert_close(s_acp, s_do_acp)


def test_unknown_method_raises():
    stats = _make_stats()
    with pytest.raises(ValueError, match="Unknown scoring"):
        score_experts(stats, "nonexistent")
