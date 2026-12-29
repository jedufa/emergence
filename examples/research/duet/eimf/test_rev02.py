"""Unit and calibration tests for REV-02 signed-marker measurement."""
from __future__ import annotations

import math

from examples.research.duet.eimf import rev02
from examples.research.duet.eimf import signed_schedule as sched


def test_schema_and_known_positive_sixrow():
    assert rev02.SCHEMA == "eimf.rev02.signed-marker.v1"
    kp = rev02.verify_known_positive()
    assert kp["passed"] is True
    assert kp["rows"] <= 6
    assert kp["zero_hidden_layers"] is True
    assert kp["zero_external_tables"] is True
    assert kp["native_positive_triple"] == [0, 5, 5]
    assert kp["native_negative_triple"] == [0, 0, 5]
    assert kp["energy_difference_1row_solves"] is True
    assert kp["input_mode"] == "external_signed_evidence"
    assert kp["externally_supplied_computation"] is True
    assert kp["external_computation"] == "x = 127 * cue * obs_fb"
    assert kp["native_controller_input"] is False
    assert kp["self_connections_required"] is True
    assert kp["representable_in_strict_dag"] is False

    ref = rev02.diagnostic_reference_state_table()
    assert ref["diagnostic_reference_only"] is True
    assert ref["inside_evolving_population"] is False
    assert ref["table_bytes"] == 96


def test_native_controller_input_verification_and_strict_dag_positive():
    src = rev02.verify_native_input_absence()
    assert src["verified_from_source"] is True
    assert src["bilinear_cue_obs_fb_present_in_native"] is False
    assert src["signed_harvest_multiplied_by_cue_in_native"] is False
    assert src["feature_8_overwritten_with_cue_in_native"] is False

    nat = rev02.evaluate_native_controller_inputs()
    assert nat["input_mode"] == "native_energy"
    assert nat["externally_supplied_computation"] is False
    pc = nat["positive_control_strict_dag"]
    assert pc["rows"] == 2
    assert pc["self_connections_required"] is False
    assert pc["representable_in_strict_dag"] is True
    assert pc["passed"] is True
    assert pc["lag7_counterfactual_delta"] == 0
    lw = nat["diagonal_loop_lag7_witness"]
    assert lw["rows"] == 1
    assert lw["self_connections_required"] is True
    assert lw["representable_in_strict_dag"] is False
    assert lw["externally_supplied_computation"] is False
    assert lw["lag7_counterfactual_delta"] > 0


def test_negative_control_fixed_slope_impossible():
    nc = rev02.negative_control_fixed_slope_impossible()
    assert nc["control"] == "negative_control_fixed_slope_impossible"
    assert nc["impossible"] is True
    assert nc["passes_as_negative_control"] is True
    assert nc["witnesses_found"] == 0
    assert nc["tested_state_settings"] > 0


def test_eimf_statistics_helper():
    st = rev02.eimf_statistics_summary()
    assert st["single_endpoint_gap_010_power_090"]["required_origins"] == 2365
    assert math.isclose(st["n_592_radius"]["radius"], 0.1116, abs_tol=5e-4)
    assert st["n_592_radius"]["excludes_010_from_zero"] is False
    assert math.isclose(st["zero_of_256_yield_bound"]["one_sided_upper_percent"], 1.16, abs_tol=0.02)


def test_three_layer_separation_and_all_conditions():
    unseen = sched.v2_schedule(4242, 128, mode="unseen_irregular", dwell_range=(16, 32), blank_prob=0.08)
    out = rev02.run_trace_3layer("sixrow_known_positive", unseen["steps"], seed=4242)
    assert set(out.keys()) == {"computational", "native_seven_action", "embodied"}
    assert out["native_seven_action"]["uses_16_features"] is True
    assert out["native_seven_action"]["tie_policy"] == "lowest_action_index_wins"
    assert "final_energy" in out["embodied"] and "final_health" in out["embodied"]
    assert "alive" in out["embodied"] and "both_polarities_exposed" in out["embodied"]

    # Check all feedback arms and interventions produce distinct expected responses.
    inf = rev02.run_trace_3layer("sixrow_known_positive", unseen["steps"], feedback_arm="informative", seed=1)
    omi = rev02.run_trace_3layer("sixrow_known_positive", unseen["steps"], feedback_arm="omitted", seed=1)
    unr = rev02.run_trace_3layer("sixrow_known_positive", unseen["steps"], feedback_arm="unrelated", seed=1)
    scr = rev02.run_trace_3layer("sixrow_known_positive", unseen["steps"], feedback_arm="scrambled", seed=1)
    rst = rev02.run_trace_3layer("sixrow_known_positive", unseen["steps"], intervention="reset", seed=1)
    shm = rev02.run_trace_3layer("sixrow_known_positive", unseen["steps"], intervention="sham", seed=1)
    res = rev02.run_trace_3layer("sixrow_known_positive", unseen["steps"], intervention="restoration", seed=1)
    assert inf["computational"]["all_three_accuracy"] >= 0.90
    assert shm["computational"]["all_three_accuracy"] == inf["computational"]["all_three_accuracy"]
    assert res["computational"]["all_three_accuracy"] == inf["computational"]["all_three_accuracy"]
    assert rst["computational"]["all_three_accuracy"] < inf["computational"]["all_three_accuracy"]
    assert omi["computational"]["all_three_accuracy"] < inf["computational"]["all_three_accuracy"]
    assert unr["computational"]["all_three_accuracy"] < inf["computational"]["all_three_accuracy"]
    assert scr["computational"]["all_three_accuracy"] < inf["computational"]["all_three_accuracy"]

    # Matched recent history separates six-row positive from last_outcome.
    assert rev02.evaluate_matched_recent_history("sixrow_known_positive")["distinguished"] is True
    assert rev02.evaluate_matched_recent_history("last_outcome")["distinguished"] is False


def test_calibration_100_panels_all_11_shortcuts_and_positives():
    cal = rev02.calibrate(n_panels=100, base_seed=50_000)
    assert cal["schema"] == "eimf.rev02.signed-marker.v1"
    assert cal["n_panels_per_strategy"] == 100
    assert cal["leakage_audit_passed"] is True
    assert len(cal["shortcut_strategies"]) == 11

    expected_shortcuts = {
        "always_gather",
        "constant_action",
        "fixed_cue",
        "state_zero_bias",
        "last_outcome",
        "lag_one_parity",
        "meal_parity",
        "packet_timer",
        "toggle_on_blank",
        "age_phase",
        "local_patch_avoidance",
    }
    assert set(cal["shortcut_strategies"]) == expected_shortcuts

    for name in expected_shortcuts:
        entry = cal["strategies"][name]
        assert entry["role"] == "shortcut_baseline"
        assert entry["overall"]["evaluated"] == 100
        assert entry["overall"]["hits"] == 0, f"shortcut {name} triggered false positive: {entry['overall']}"
        assert entry["overall"]["rate"] == 0.0
        assert entry["overall"]["one_sided_upper"] < 0.05

    kp = cal["strategies"]["sixrow_known_positive"]
    assert kp["role"] == "known_positive_sixrow"
    assert kp["inside_evolving_population"] is True
    assert kp["diagnostic_reference_only"] is False
    assert kp["overall"]["evaluated"] == 100
    assert kp["overall"]["rate"] >= 0.95

    ref = cal["strategies"]["diagnostic_reference_only_state_table"]
    assert ref["role"] == "diagnostic_reference_only"
    assert ref["diagnostic_reference_only"] is True
    assert ref["inside_evolving_population"] is False
    assert ref["overall"]["evaluated"] == 100
    # The 96-byte 2-state overwrite table tracks immediate reversals (>=95% per
    # tracking family) but cannot integrate older evidence across conflicting
    # recent observations (0/100 on matched_recent_history, 0/100 overall).
    assert ref["families"]["unseen_irregular"]["rate"] >= 0.95
    assert ref["families"]["steady_and_blanks"]["rate"] == 1.0
    assert ref["families"]["mixed_parity_gaps"]["rate"] == 1.0
    assert ref["families"]["cue_relabeling"]["rate"] == 1.0
    assert ref["families"]["interventions"]["rate"] == 1.0
    assert ref["families"]["matched_recent_history"]["hits"] == 0
    assert ref["overall"]["hits"] == 0

    # Item 5: native vs externally supplied signed evidence separation.
    nat = cal["native_controller_inputs"]
    assert nat["externally_supplied_computation"] is False
    assert nat["input_mode"] == "native_energy"
    assert nat["native_input_verification"]["bilinear_cue_obs_fb_present_in_native"] is False
    assert nat["positive_control_strict_dag"]["lag7_counterfactual_delta"] == 0
    assert nat["diagonal_loop_lag7_witness"]["lag7_counterfactual_delta"] > 0

    ext = cal["externally_supplied_signed_evidence"]
    assert ext["externally_supplied_computation"] is True
    assert ext["external_computation"] == "x = 127 * cue * obs_fb"
    assert ext["native_controller_input"] is False
    assert ext["strategies"]["sixrow_known_positive"]["overall"]["hits"] >= 95

    # Item 8: scientific_sha256 separated from execution metadata & byte-identical across runs.
    assert len(cal["scientific_sha256"]) == 64
    assert cal["sha256"] == cal["scientific_sha256"]
    assert "elapsed_seconds" in cal["execution_metadata"]
    assert cal["execution_metadata"]["timing_excluded_from_scientific_sha256"] is True
    assert len(cal["execution_metadata_sha256"]) == 64
    cal2 = rev02.calibrate(n_panels=100, base_seed=50_000)
    assert cal2["scientific_sha256"] == cal["scientific_sha256"]


def test_abstention_when_information_insufficient():
    short = sched.v2_schedule(999, 6, mode="steady")
    out = rev02.run_trace_3layer("sixrow_known_positive", short["steps"], seed=999)
    assert out["computational"]["abstained"] is True
    assert out["computational"]["evaluated_probes"] == 0
    assert out["computational"]["all_three_accuracy"] is None
