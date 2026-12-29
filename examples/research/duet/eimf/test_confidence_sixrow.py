"""Tests for diagnostic-only <=6-row confidence and generalization audit."""
from __future__ import annotations

import pytest

from examples.research.duet.eimf import confidence_sixrow as cs
from examples.research.duet.eimf import sixrow_accessibility as sa


@pytest.fixture(scope="module")
def study() -> dict:
    return cs.build(panels=128, total_ticks=120, base_seed=20261229)


def test_schema_and_safety_boundaries(study: dict) -> None:
    assert study["schema"] == cs.SCHEMA == "eimf.confidence-sixrow.v1"
    assert study["classification"] == "diagnostic_only"
    assert study["status"] == "diagnostic"
    assert study["evolved_through_selection"] is False
    assert study["living_benefit_demonstrated"] is False
    assert study["promotion_gate"] == (
        "Requires emergence via natural evolution and demonstrated benefit in living organisms"
    )
    assert study["max_rows"] == 6
    assert study["zero_hidden_layers"] is True
    assert study["zero_external_tables"] is True
    assert study["diagnostic_reference_only"] is True
    assert study["inside_evolving_population"] is False
    assert study["execution_authority"] is False
    assert study["input_mode"] == "external_signed_evidence"
    assert study["externally_supplied_computation"] is True
    assert len(study["scientific_sha256"]) == 64
    assert study["sha256"] == study["scientific_sha256"]
    assert "elapsed_seconds" in study["execution_metadata"]
    assert study["execution_metadata"]["timing_excluded_from_scientific_sha256"] is True
    assert len(study["execution_metadata_sha256"]) == 64

    for group in (study["primary_circuits"], study["variant_circuits"]):
        for name, spec in group.items():
            assert 1 <= spec["rows"] <= 6, f"{name} exceeded 6 rows"
            assert sa.enforce_sixrow(spec["strands"]) == spec["rows"]
            assert spec["classification"] == "diagnostic_only"
            assert spec["status"] == "diagnostic"
            assert spec["evolved_through_selection"] is False
            assert spec["living_benefit_demonstrated"] is False
            assert spec["promotion_gate"] == cs.PROMOTION_GATE
            assert spec["zero_hidden_layers"] is True
            assert spec["zero_external_tables"] is True
            assert spec["diagnostic_reference_only"] is True
            assert spec["inside_evolving_population"] is False
            assert spec["execution_authority"] is False


def test_fail_closed_validation() -> None:
    with pytest.raises(ValueError):
        cs._make_strands(7, ())
    with pytest.raises(ValueError):
        cs._loop_idx(1, 2)  # must be lower-triangular (col <= row)
    with pytest.raises(ValueError):
        cs.build(panels=50)  # must evaluate >= 100 independent panels


def test_determinism_and_seal() -> None:
    a = cs.build(panels=100, total_ticks=96, base_seed=42)
    b = cs.build(panels=100, total_ticks=96, base_seed=42)
    assert a["scientific_sha256"] == b["scientific_sha256"]
    assert a["sha256"] == b["sha256"] == a["scientific_sha256"]
    assert a["execution_metadata"]["elapsed_seconds"] != b["execution_metadata"]["elapsed_seconds"]
    assert a["execution_metadata_sha256"] != b["execution_metadata_sha256"]
    assert a["evaluations"]["primary"]["imperfect_noisy"]["hysteresis"]["active_accuracy_mean"] == (
        b["evaluations"]["primary"]["imperfect_noisy"]["hysteresis"]["active_accuracy_mean"]
    )


def test_all_five_regimes_leakage_clean(study: dict) -> None:
    audits = study["evaluations"]["leakage_audits"]
    assert set(audits.keys()) == set(cs.REGIMES)
    for regime, audit in audits.items():
        assert audit["passed"] is True, f"leakage audit failed for {regime}"
        assert audit["leaked_pairs"] == []
        assert audit["n_schedules"] == 128
        assert abs(audit["prev_blank_to_switched_r"]) < 0.05


def test_four_families_across_five_regimes(study: dict) -> None:
    ev = study["evaluations"]
    assert ev["panels"] >= 100
    assert set(ev["primary"].keys()) == set(cs.REGIMES)
    for regime, table in ev["primary"].items():
        assert set(table.keys()) == set(cs.PRIMARY_STRATEGIES)
        for strat, row in table.items():
            assert 1 <= row["rows"] <= 6
            assert row["panels"] == 128
            assert row["classification"] == "diagnostic_only"
            assert row["status"] == "diagnostic"
            assert row["evolved_through_selection"] is False
            assert row["living_benefit_demonstrated"] is False
            assert row["promotion_gate"] == cs.PROMOTION_GATE
            assert row["diagnostic_reference_only"] is True
            assert row["inside_evolving_population"] is False
            if regime == "costly_information":
                for proto in ("confidence_gated", "always_sample"):
                    lo, hi = row[proto]["panel_profitable"]["interval"]
                    assert 0.0 <= lo <= hi <= 1.0
            else:
                lo, hi = row["panel_acc_ge_80"]["interval"]
                assert 0.0 <= lo <= hi <= 1.0

    # (a) Imperfect / noisy evidence (reliability < 1).
    noisy = ev["primary"]["imperfect_noisy"]
    assert 0.45 <= noisy["timer"]["accuracy_mean"] <= 0.55
    assert noisy["hysteresis"]["active_accuracy_mean"] > noisy["last_outcome"]["active_accuracy_mean"] + 0.08
    assert noisy["hysteresis"]["active_accuracy_mean"] > noisy["fixed_counter"]["active_accuracy_mean"] + 0.20
    assert noisy["hysteresis"]["abstention_rate_mean"] > 0.10
    assert noisy["hysteresis"]["reversal_latency_mean"] < noisy["fixed_counter"]["reversal_latency_mean"]

    # (b) Repeated consistent observations.
    cons = ev["primary"]["repeated_consistent"]
    assert 0.45 <= cons["timer"]["accuracy_mean"] <= 0.55
    assert cons["hysteresis"]["active_accuracy_mean"] == 1.0
    assert cons["fixed_counter"]["active_accuracy_mean"] == 1.0
    assert cons["hysteresis"]["accuracy_mean"] > cons["last_outcome"]["accuracy_mean"] + 0.05

    # (c) Single contradictions (established t>=2 and early t=1).
    glitch = ev["primary"]["single_contradiction"]
    assert glitch["last_outcome"]["established_glitch_resistance_pooled"]["k"] == 0
    assert glitch["last_outcome"]["established_glitch_resistance_pooled"]["n"] == 896
    assert glitch["fixed_counter"]["established_glitch_resistance_pooled"]["k"] == 896
    assert glitch["fixed_counter"]["early_glitch_resistance_pooled"]["k"] == 0
    assert glitch["hysteresis"]["established_glitch_resistance_pooled"]["k"] == 896
    assert glitch["hysteresis"]["early_glitch_resistance_pooled"]["k"] == 0
    assert glitch["hysteresis"]["panel_all_est_glitches_resisted"]["successes"] == 128
    assert 0.40 <= glitch["timer"]["established_glitch_resistance_pooled"]["rate"] <= 0.60

    # Variant hyst2_iir catches even the early t=1 glitch.
    hyst2_g = ev["algebraic_variants"]["single_contradiction"]["hyst2_iir"]
    assert hyst2_g["early_glitch_resistance_pooled"]["k"] == 128
    assert hyst2_g["established_glitch_resistance_pooled"]["k"] == 896

    # (d) Sustained contradiction / true reversal.
    rev = ev["primary"]["sustained_contradiction"]
    assert rev["last_outcome"]["reversal_latency_mean"] < 1.5
    assert rev["hysteresis"]["reversal_latency_mean"] < 4.0
    assert rev["fixed_counter"]["reversal_latency_mean"] > 8.0
    assert rev["hysteresis"]["active_accuracy_mean"] > rev["fixed_counter"]["active_accuracy_mean"] + 0.20
    assert rev["hysteresis"]["reversal_sensitivity_pooled"]["rate"] > 0.95

    # (e) Costly information acquisition (explicit always_sample vs confidence_gated tradeoff).
    cost = ev["primary"]["costly_information"]
    assert cost["hysteresis"]["always_sample"]["net_energy_mean"] > cost["last_outcome"]["always_sample"]["net_energy_mean"]
    assert cost["hysteresis"]["always_sample"]["net_energy_mean"] > cost["fixed_counter"]["always_sample"]["net_energy_mean"] + 80.0
    assert cost["timer"]["always_sample"]["net_energy_mean"] < -40.0
    # Silent-success desaturation reverses the ranking under confidence_gated.
    assert cost["fixed_counter"]["confidence_gated"]["net_energy_mean"] > cost["hysteresis"]["confidence_gated"]["net_energy_mean"]
    assert cost["hysteresis"]["confidence_gated"]["net_energy_mean"] > cost["last_outcome"]["confidence_gated"]["net_energy_mean"] + 30.0
    assert cost["hysteresis"]["confidence_gated"]["sampling_rate_mean"] < 0.50

    # Cost sweep monotonicity and crossover.
    sweep = ev["cost_sweep"]
    always_h = [sweep[f"{c:.1f}"]["hysteresis"]["always_sample_net_energy_mean"] for c in cs.COST_SWEEP]
    assert all(always_h[i] > always_h[i + 1] for i in range(len(always_h) - 1))
    assert sweep["0.4"]["hysteresis"]["always_sample_net_energy_mean"] > sweep["0.4"]["hysteresis"]["gated_net_energy_mean"]
    assert sweep["0.8"]["hysteresis"]["gated_net_energy_mean"] > sweep["0.8"]["hysteresis"]["always_sample_net_energy_mean"]


def test_double_glitch_abstention_probe(study: dict) -> None:
    dg = study["evaluations"]["double_glitch_probe"]
    assert dg["last_outcome"]["flipped_wrong_on_2_glitches"] is True
    assert dg["hysteresis"]["resisted_1_glitch"] is True
    assert dg["hysteresis"]["abstained_on_2_glitches"] is True
    assert dg["hysteresis"]["flipped_wrong_on_2_glitches"] is False
    assert dg["hyst2_iir"]["after_2_glitches"] == 1


def test_algebraic_theorems_and_accessibility(study: dict) -> None:
    alg = study["algebra_and_accessibility"]
    apt = alg["autonomous_period_theorem"]
    assert apt["matrices_checked"] == 27
    assert apt["max_autonomous_period"] <= 2
    assert apt["theorem_verified"] is True

    sat = alg["saturation_and_readout_theorems"]
    assert sat["last_outcome"]["reversal_latency_from_saturation"] == 1
    assert sat["fixed_counter"]["reversal_latency_from_saturation"] == 9
    assert sat["fixed_counter"]["saturates_at_1023"] is True
    assert sat["hyst2_iir"]["reversal_latency_from_saturation"] == 6
    assert sat["hysteresis"]["reversal_latency_from_saturation"] == 3
    assert sat["hysteresis"]["saturates_at_1023"] is False
    assert sat["hysteresis"]["distinct_linear_vote_levels"] == 5
    assert sat["hysteresis"]["blank_ticks_until_abstention"] == 3
    assert sat["hyst6_35_t1"]["blank_ticks_until_abstention"] == 5
    assert sat["hyst6_anc_t2"]["blank_ticks_until_abstention"] == 3
    assert sat["fixed_counter"]["blank_ticks_until_abstention"] is None
    assert sat["hyst2_iir"]["blank_ticks_until_abstention"] is None

    assert alg["edits_from_zero"] == {
        "last_outcome": 2,
        "fixed_counter": 3,
        "hyst2_iir": 5,
        "hysteresis": 14,
    }
    assert alg["pairwise_l1_distances"]["last_outcome->fixed_counter"] == 1
    assert alg["last_outcome_to_hyst2_bridge"]["resists_early_t1_glitch"] is True

    nh = alg["single_edit_neighborhoods"]
    assert nh["last_outcome"]["total_single_edit_proposals"] == 40
    assert nh["last_outcome"]["counts"]["gains_glitch_resistance_slower_reversal"] == 2
    assert nh["fixed_counter"]["total_single_edit_proposals"] == 40
    assert nh["hyst2_iir"]["total_single_edit_proposals"] == 88
    assert nh["hysteresis"]["total_single_edit_proposals"] == 360
    assert nh["hysteresis"]["non_deleterious_rate"] > 0.85
