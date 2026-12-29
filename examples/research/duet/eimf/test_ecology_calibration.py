"""Unit and calibration regression tests for ecology_calibration.py."""
from __future__ import annotations

import math

import pytest

from examples.research.duet.eimf import ecology_calibration as ec


def test_simplified_gather_advantage_and_d4_144_512():
    assert math.isclose(ec.D4_FROZEN_BAD_MARKER_PROB, 144 / 512)
    assert math.isclose(ec.D4_FROZEN_MARGINAL_BAD_PROB, 144 / 1024)
    # Exact W32 gather-minus-rest advantage: u * (1 - 2 * p) - 1
    assert math.isclose(ec.gather_advantage_over_rest(6, 144 / 512), 6 * (7 / 16) - 1)
    assert math.isclose(ec.gather_advantage_over_rest(6, 5 / 12), 0.0, abs_tol=1e-12)
    assert math.isclose(ec.gather_advantage_over_rest(6, 0.70), 6 * (-0.40) - 1)
    assert math.isclose(ec.breakeven_spoilage_prob(6), 5 / 12)
    stats = ec.d4_frozen_design_stats()
    assert stats["p_bad_given_bad_marker"] == pytest.approx(144 / 512)
    assert all(row["bad_marker_net_positive"] for row in stats["by_uptake"])


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="even"):
        ec.EcologyConfig(name="bad_w", width=15)
    with pytest.raises(ValueError, match="spoilage"):
        ec.EcologyConfig(name="bad_p", bad_marker_p_bad=1.2)
    with pytest.raises(ValueError, match="cue_reliability"):
        ec.EcologyConfig(name="bad_r", cue_reliability=0.3)
    with pytest.raises(ValueError, match="uncertainty_mode"):
        ec.EcologyConfig(name="bad_u", uncertainty_mode="unknown")


def test_all_strategies_and_separate_outcomes_positive_vs_negative():
    seeds = (920000011, 920001021)
    pos = ec.EcologyConfig(
        name="pos_test",
        bad_marker_p_bad=144 / 512,
        cue_reliability=1.0,
        dwell_ticks=64,
        uncertainty_mode="spatial",
        horizon=200,
    )
    neg = ec.EcologyConfig(
        name="neg_test",
        bad_marker_p_bad=0.90,
        cue_reliability=1.0,
        dwell_ticks=64,
        uncertainty_mode="spatial",
        horizon=240,
    )
    r_pos = ec.evaluate_regime(pos, seeds=seeds)
    r_neg = ec.evaluate_regime(neg, seeds=seeds)

    # Every required non-learning baseline plus diagnostic-only adaptive reference is present
    expected = set(ec.NON_LEARNING_STRATEGIES) | {"adaptive"}
    assert set(r_pos["strategies"]) == expected
    assert set(r_neg["strategies"]) == expected
    assert r_pos["strategies"]["adaptive"]["diagnostic_reference_only"] is True
    for s in ec.NON_LEARNING_STRATEGIES:
        assert r_pos["strategies"][s]["diagnostic_reference_only"] is False

    # Births, survival, and resource efficiency reported separately
    assert set(r_pos["strongest_non_learning"]) == {
        "survival_rate",
        "mean_final_alive_fraction",
        "mean_births",
        "mean_good_gather_rate",
        "mean_net_energy_per_decision",
    }

    # Positive 144/512 design: bad-marker return is positive, always_gather harvests positively
    assert r_pos["simplified"]["gather_adv_bad_marker"] > 0
    assert r_pos["strategies"]["always_gather"]["mean_net_intake_per_gather"] > 0
    assert r_pos["target_check"]["good_gather_rate_clears_10pp"] is False
    # Realized bad-marker rate is tracked separately from frozen design 144/512
    for s in ("always_gather", "fixed_cue"):
        assert 0.0 <= r_pos["strategies"][s]["realized_bad_on_bad_marker"] <= 1.0
        assert r_pos["strategies"][s]["within_lifetime_multi_polarity"] > 0.0

    # Strong negative regime: adaptive diagnostic reference beats non-learning on persistence and births
    assert r_neg["simplified"]["gather_adv_bad_marker"] < 0
    assert r_neg["target_check"]["persistence_gap_vs_strongest"] >= ec.PROVISIONAL_TARGET_PP
    assert r_neg["target_check"]["persistence_clears_10pp"] is True
    assert r_neg["target_check"]["births_gap_vs_strongest"] > 0


def test_reliability_dwell_and_spatial_vs_temporal_effects():
    seeds = (920002031, 920003041)
    iid_uninf = ec.EcologyConfig(
        name="iid_uninf",
        bad_marker_p_bad=0.80,
        cue_reliability=0.50,
        dwell_ticks=64,
        uncertainty_mode="temporal",
        block_ticks=1,
        horizon=300,
    )
    spatial = ec.EcologyConfig(
        name="spat",
        bad_marker_p_bad=0.80,
        cue_reliability=1.0,
        dwell_ticks=64,
        uncertainty_mode="spatial",
        horizon=200,
    )
    temporal = ec.EcologyConfig(
        name="temp",
        bad_marker_p_bad=0.80,
        cue_reliability=1.0,
        dwell_ticks=64,
        uncertainty_mode="temporal",
        horizon=200,
    )
    r_uninf = ec.evaluate_regime(iid_uninf, seeds=seeds, strategies=("always_gather", "adaptive"))
    r_spat = ec.evaluate_regime(spatial, seeds=seeds, strategies=("always_gather", "adaptive"))
    r_temp = ec.evaluate_regime(temporal, seeds=seeds, strategies=("always_gather", "adaptive"))

    # Memoryless i.i.d. uninformative cue eliminates adaptive's good-gather-rate and persistence edge
    assert abs(r_uninf["target_check"]["good_gather_rate_gap_vs_strongest"]) < 0.05
    assert r_uninf["strategies"]["adaptive"]["mean_final_alive_fraction"] <= 0.05
    # Temporal mode with reliable cues & dwell=64 breaks lose_shift free ride while adaptive retains edge
    assert r_temp["target_check"]["persistence_gap_vs_strongest"] >= ec.PROVISIONAL_TARGET_PP
    # Spatial patch lock yields higher same-patch correlation than temporal independent noise
    sc_spat = r_spat["strategies"]["always_gather"]["spatial_same_patch_corr"]
    sc_temp = r_temp["strategies"]["always_gather"]["spatial_same_patch_corr"]
    assert sc_spat is not None and sc_temp is not None
    assert sc_spat > sc_temp
    # Realized exposure fields are non-negative and bounded
    st = r_spat["strategies"]["always_gather"]
    assert 0.0 <= st["depletion_rate"] <= 1.0
    assert 0.0 <= st["repeat_visit_rate"] <= 1.0
    assert 0.0 <= st["capacity_hit_fraction"] <= 1.0
    assert st["mean_move_cost"] >= 0.0


def test_run_suite_deterministic_digest():
    cfg = ec.EcologyConfig(name="mini", horizon=60, initial_pop=16, capacity=32, width=8)
    a = ec.run_suite(regimes=[cfg], seeds=(920004051,))
    b = ec.run_suite(regimes=[cfg], seeds=(920004051,))
    assert a["schema"] == ec.SCHEMA
    assert a["execution_authority"] is False
    assert a["sha256"] == b["sha256"]
