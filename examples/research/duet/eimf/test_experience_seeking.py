"""Deterministic tests for Week 2 experience-seeking and confidence battery."""
from __future__ import annotations

from examples.research.duet.eimf import experience_seeking as es


def test_v2_schedule_audit_passes_and_v1_leaks():
    audit = es.audit_v2_schedule_suite(n_seeds=12, total_ticks=96)
    assert audit["all_v2_passed"] is True
    for mode, info in audit["v2_modes"].items():
        assert info["audit_passed"] is True, mode
        assert info["leaked_features"] == [], mode
    assert audit["v1_regression"]["audit_passed"] is False
    assert audit["v1_regression"]["non_blank_acc"] == 1.0


def test_positive_controls_pass_and_shortcuts_fail():
    ctrls = es.build_diagnostic_controllers()
    for name, info in ctrls.items():
        assert info["classification"] == "diagnostic_only"
        assert info["inside_evolving_population"] is False
        res = es.evaluate_controller_battery(name, info, n_episodes=24)
        assert res["contrasts"]["memory_sham_reset_divergences"] == 0, name
        assert res["contrasts"]["controller_sham_divergences"] == 0, name
        assert res["contrasts"]["pre_switch_anticipation_divergences"] == 0, name
        assert 0.40 <= res["profitability_check"]["informative_good_rate"] <= 0.60
        assert 0.40 <= res["profitability_check"]["uninformative_good_rate"] <= 0.60
        if info["role"] == "positive_control":
            assert res["passed_staged_assay"] is True, f"{name} failed: {res['contrasts']}"
            # Under non-lethal equal-cost exposure, positive controls MUST recover high adaptation!
            assert res["sampling"]["p_adapt_controlled_nonlethal"] >= 0.85, name
        else:
            assert res["passed_staged_assay"] is False, f"shortcut {name} falsely passed!"


def test_small_experience_seeking_build_deterministic():
    r1 = es.build(n_episodes=16, n_origins=8, ticks=128, pop_size=16)
    r2 = es.build(n_episodes=16, n_origins=8, ticks=128, pop_size=16)
    assert r1 == r2
    assert r1["status"] == "COMPLETE"
    assert r1["schema"] == "eimf.experience-seeking.v2"
    assert r1["execution_authority"] is False
    d = r1["stage_d_native_confidence"]["diagnostic_baselines"]
    assert d["native_multi_row_hysteresis"]["meets_criteria"] is True
    assert d["native_2row_energy_diff"]["meets_criteria"] is False
    assert "abstention_rate_rc" in d["native_multi_row_hysteresis"]
    assert "good_patch_acc" in d["native_multi_row_hysteresis"]
