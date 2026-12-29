"""Deterministic tests for P2 pilot.py and living_assay.py (compact fixtures)."""
from __future__ import annotations

import math

import pytest

from examples.research.duet.eimf import rev02
from examples.research.duet.eimf import yield_bounds
from examples.research.duet.sixrow import (
    ALL_ARMS,
    DIAGNOSTIC_ARMS,
    EVOLVING_ARMS,
    MAX_ROWS,
    make_request,
    run_sixrow_campaign,
)
from examples.research.duet.sixrow import living_assay as la
from examples.research.duet.sixrow import pilot as pmod


def test_dag_net_matches_native_sixrow_engine_logits():
    """Verify Python express_dag_net/step_dag_net/logits match C++ sixrow_engine.hpp bit-for-bit."""
    req = make_request(
        origins=[990001],
        horizon_ticks=16,
        arms=["active"],
        rows=6,
        init_rows=4,
        input_mode="external_signed_evidence",
        ecology=dict(p_bad=0.55, uptake_base=8, carrying_base=80, growth_base=4, wdl_damage=0, jungle_damage_threshold=64),
        batch_width=1,
        dispatch_ticks=16,
        backend="cpu",
        workers=1,
        sample_horizons=[15, 16],
        sample_size=64,
    )
    res = run_sixrow_campaign(req)
    snaps = {int(s["tick"]): s["samples"] for s in res["worlds"][0]["snapshots"]}
    pre_by_uid = {int(a["uid"]): a for a in snaps[15]}
    checked_logits = 0
    checked_step = 0
    for agent in snaps[16]:
        fl = agent["features_and_logits"]
        if fl is None:
            continue
        # Native logits and lowest-index tie-break must match exactly.
        logits, act = pmod.native_logits_from_features(
            agent["native_policy_weights"], fl["features"], fl["sixrow_offsets"]
        )
        assert logits == fl["logits"]
        assert act == fl["action"]
        checked_logits += 1
        # Compare tick-15 post-state -> tick-16 pre-decision offsets and post-step state.
        prev = pre_by_uid.get(int(agent["uid"]))
        if prev is not None and fl["tick"] == 15:
            net = pmod._agent_dag_net(agent)
            h_before = list(prev["private_state"])
            offsets = pmod.dag_motor_offsets(net, h_before, gain=pmod.GAIN)
            assert offsets == fl["sixrow_offsets"]
            x_t = pmod.EVIDENCE_SCALE * int(fl["cue"]) * int(fl["obs_feedback"])
            h_after = pmod.step_dag_net(net, h_before, x_t)
            assert h_after == agent["private_state"]
            checked_step += 1
    assert checked_logits >= 1 and checked_step >= 1


def test_dag_net_decays_to_zero_after_six_blanks():
    """Strictly lower-triangular <=6-row mem::Net cannot retain state past 5 blank ticks."""
    # Max-depth 6-row chain: sense[0]=1, edges[i][i-1]=1 for i=1..5, motor[5][5]=1.
    genes = [0] * pmod._offset_length(6)
    genes[0] = 1
    for i in range(1, 6):
        genes[pmod._offset_length(i) + 9 + 2 * (i - 1)] = 1
    genes[pmod._offset_length(5) + 2 + 5] = 1
    net = pmod.express_dag_net(genes, 6)
    assert net["strictly_lower_triangular"] is True
    assert net["circuit_depth"] == 6
    assert net["max_blank_retention_ticks"] == 5

    h = [0] * 6
    for _ in range(6):
        h = pmod.step_dag_net(net, h, pmod.EVIDENCE_SCALE)
    assert all(v > 0 for v in h)
    # After 5 blanks, row 5 still retains signal; after 6 blanks, every row is strictly 0.
    for _ in range(5):
        h = pmod.step_dag_net(net, h, 0)
    assert h[:5] == [0, 0, 0, 0, 0] and h[5] > 0
    h = pmod.step_dag_net(net, h, 0)
    assert h == [0, 0, 0, 0, 0, 0]


def test_protected_origins_at_least_twenty_percent_and_deterministic():
    origins = pmod.build_origin_ids(256)
    assert len(origins) == 256 and len(set(origins)) == 256
    p1 = pmod.select_protected_origins(origins)
    p2 = pmod.select_protected_origins(origins)
    assert p1 == p2
    assert len(p1) >= math.ceil(0.20 * 256) == 52
    assert set(p1).issubset(set(origins))

    # Even for small panels, >= 20% holds.
    small = pmod.build_origin_ids(8)
    ps = pmod.select_protected_origins(small, target_fraction=0.20)
    assert len(ps) >= math.ceil(0.20 * 8) == 2


def test_compact_pilot_schema_funnel_isolation_and_contrasts():
    report, subjects = pmod.run_pilot(
        n_origins=4,
        horizon_ticks=128,
        sample_horizons=[0, 64, 128],
        sample_size=4,
        backend="cpu",
        batch_width=4,
        workers=2,
        include_diagnostics=True,
        n_promising_assay=2,
        n_random_protected_assay=2,
    )
    assert report["schema"] == pmod.SCHEMA
    assert report["execution_authority"] is False
    assert report["experimental_status"] == "unqualified"
    assert report["erg_commissioned"] is False
    assert report["max_rows"] <= MAX_ROWS
    assert report["schedule_audit"]["leakage_audit_passed"] is True
    assert report["design"]["ecology_analytical"]["bad_marker_net_negative"] is True
    assert report["design"]["protected_fraction"] >= 0.20
    assert report["funnel_stages"] == list(pmod.FUNNEL_STAGES)
    assert len(report["funnel_stages"]) == 10

    # Strict arm isolation between evolving and diagnostic-only references.
    for arm in EVOLVING_ARMS:
        a = report["arms"][arm]
        assert a["diagnostic_only"] is False
        assert a["inside_evolving_population"] is True
        counts = [a["funnel_chained"][s] for s in pmod.FUNNEL_STAGES]
        # Monotonicity of chained 10-stage funnel.
        assert counts == sorted(counts, reverse=True)
        assert counts[0] == 4
        for r_str in a["exposure"]["sampled_agent_row_histogram"]:
            assert 0 <= int(r_str) <= MAX_ROWS
        bt = a["blocked_transition"]
        if bt["first_zero_stage"] is not None:
            assert a["funnel_chained"][bt["first_zero_stage"]] == 0
    for arm in DIAGNOSTIC_ARMS:
        a = report["arms"][arm]
        assert a["diagnostic_only"] is True
        assert a["inside_evolving_population"] is False

    # Required paired contrasts.
    assert "active_vs_masked" in report["paired_contrasts"]
    assert "active_vs_uninformative" in report["paired_contrasts"]
    assert "active_vs_baseline" in report["paired_contrasts"]
    assert report["paired_contrasts"]["active_vs_masked"]["paired_origins"] == 4
    assert report["paired_contrasts"]["active_vs_uninformative"]["paired_origins"] == 4

    # Exact Clopper-Pearson 0/256 upper bound (~1.16%).
    ref = report["reference_bounds"]["zero_of_256_one_sided_upper_95"]
    exact = yield_bounds.interval(0, 256)["one_sided_upper"]
    assert math.isclose(ref, exact, rel_tol=0.0, abs_tol=1e-12)
    assert 0.011 < ref < 0.012

    # Honest status vocabulary only.
    for claim in report["claims"].values():
        assert claim["status"] in {"observed", "unresolved", "falsified"}
    assert report["claims"]["dag_multi_blank_retention_possible"]["status"] == "falsified"
    assert report["claims"]["evolvable_self_connections_tested_in_pilot"]["status"] == "unresolved"

    # Item 2: corrected pilot interpretation.
    interp = report["interpretation"]
    assert interp["topology_tested"] == "j<i"
    assert interp["self_connections_enabled"] is False
    assert interp["tested_evolvable_self_connections"] is False
    assert interp["externally_supplied_computation"] is True
    assert interp["external_computation"] == "x = 127 * cue * obs_fb"
    assert interp["does_not_show_sixrow_evolution_fails_with_self_connections"] is True

    # Item 3: representability enforcement & external diagnostic segregation.
    ext_names = {r["name"] for r in report["external_diagnostic_references"]}
    assert "ref_sixrow_selfloop_positive_1row" in ext_names
    assert "arm_adaptive" in ext_names
    assert "arm_inactive" in ext_names
    for r in report["external_diagnostic_references"]:
        assert r["representable_by_evolving_arm"] is False

    # Item 8: deterministic scientific_sha256 separated from execution_metadata.
    assert len(report["scientific_sha256"]) == 64
    assert report["sha256"] == report["scientific_sha256"]
    assert "evolving_build_sha256" in report["execution_metadata"]
    assert "total_wall_seconds" in report["execution_metadata"]
    assert "evolving_build_sha256" not in report["scientific_provenance"]
    assert report["execution_metadata"]["timing_excluded_from_scientific_sha256"] is True
    assert len(report["execution_metadata_sha256"]) == 64

    # Selected assay subjects include both promising and random_protected strata + diagnostic refs.
    strata = {s["stratum"] for s in subjects}
    assert "promising" in strata
    assert "random_protected" in strata
    assert "control_baseline" in strata
    assert "diagnostic_adaptive" in strata


def test_scientific_sha256_byte_identical_across_runs_and_representability_gate():
    """Item 3 & Item 8: identical scientific_sha256 across runs; reject unrepresentable controls."""
    r1, s1 = pmod.run_pilot(
        n_origins=2, horizon_ticks=64, sample_horizons=[0, 64], sample_size=2,
        backend="cpu", batch_width=2, workers=1, include_diagnostics=True,
        n_promising_assay=1, n_random_protected_assay=1,
    )
    r2, s2 = pmod.run_pilot(
        n_origins=2, horizon_ticks=64, sample_horizons=[0, 64], sample_size=2,
        backend="cpu", batch_width=2, workers=1, include_diagnostics=True,
        n_promising_assay=1, n_random_protected_assay=1,
    )
    assert r1["scientific_sha256"] == r2["scientific_sha256"]
    assert r1["sha256"] == r2["sha256"] == r1["scientific_sha256"]
    assert r1["execution_metadata"]["total_wall_seconds"] != r2["execution_metadata"]["total_wall_seconds"]
    assert r1["execution_metadata_sha256"] != r2["execution_metadata_sha256"]

    # Living assay suite hash separation & strict representability segregation.
    a1 = la.run_living_assay_suite(s1, arm_self_connections=False, arm_input_mode="external_signed_evidence")
    a2 = la.run_living_assay_suite(s2, arm_self_connections=False, arm_input_mode="external_signed_evidence")
    assert a1["scientific_sha256"] == a2["scientific_sha256"]
    assert a1["sha256"] == a2["sha256"] == a1["scientific_sha256"]
    assert a1["execution_metadata"]["elapsed_seconds"] != a2["execution_metadata"]["elapsed_seconds"]
    assert a1["execution_metadata_sha256"] != a2["execution_metadata_sha256"]
    assert a1["externally_supplied_computation"] is True
    assert a1["external_computation"] == "x = 127 * cue * obs_fb"
    ext_labels = {r["label"] for r in a1["external_diagnostic_references"]}
    assert "ref_sixrow_selfloop_positive_1row" in ext_labels
    for r in a1["external_diagnostic_references"]:
        assert r["representable_by_evolving_arm"] is False

    # Fail-closed: cannot pair j <= i self-loop control with j < i evolving arm!
    with pytest.raises(ValueError, match="NOT representable"):
        la.run_living_assay_suite(
            [],
            paired_positive_controls=[la.make_known_positive_reference()],
            arm_self_connections=False,
            arm_input_mode="external_signed_evidence",
        )
    # Fail-closed: cannot pair external signed-evidence control with native_energy arm!
    with pytest.raises(ValueError, match="NOT representable"):
        la.run_living_assay_suite(
            [],
            paired_positive_controls=[la.make_known_positive_reference()],
            arm_self_connections=True,
            arm_input_mode="native_energy",
        )


def test_self_connection_comparison_native_energy_cuda_and_parity():
    """Item 4: opt-in native-energy self_connections False vs True comparison with CPU/CUDA parity."""
    with pytest.raises(ValueError, match="native_energy"):
        pmod.run_self_connection_comparison(n_origins=2, horizon_ticks=64, input_mode="external_signed_evidence")

    comp = pmod.run_self_connection_comparison(
        n_origins=4,
        horizon_ticks=256,
        backend="cuda",
        batch_width=4,
        dispatch_ticks=64,
        parity_origins=2,
        parity_ticks=128,
        input_mode="native_energy",
        growth_mode="silent_copy",
    )
    assert comp["schema"] == "eiel.sixrow_self_connection_comparison.v1"
    assert comp["input_mode"] == "native_energy"
    assert comp["externally_supplied_computation"] is False
    assert comp["native_sensors_unchanged"] is True
    assert comp["max_rows"] == MAX_ROWS
    assert len(comp["scientific_sha256"]) == 64
    assert comp["sha256"] == comp["scientific_sha256"]
    assert comp["execution_metadata"]["timing_excluded_from_scientific_sha256"] is True

    f_arm = comp["arms"]["self_connections_false"]
    t_arm = comp["arms"]["self_connections_true"]
    assert f_arm["architecture"] == "j<i"
    assert f_arm["diag_nonzero_agents"] == 0
    assert f_arm["diag_copies"] == 0
    assert f_arm["lag7_hidden_delta"] == 0
    assert f_arm["lag7_score_delta"] == 0
    assert f_arm["lag7_action_delta"] == 0
    assert t_arm["architecture"] == "j<=i"
    assert comp["cpu_cuda_parity"]["self_connections_false"]["exact_parity"] is True
    assert comp["cpu_cuda_parity"]["self_connections_true"]["exact_parity"] is True
    assert comp["positive_control_checks"]["self_connections_false"]["lag7_hidden_delta"] is False
    assert comp["positive_control_checks"]["self_connections_false"]["selfloop_witness_rejected_as_external_diagnostic"] is True
    assert comp["positive_control_checks"]["self_connections_true"]["lag7_hidden_delta"] is True


def test_extinction_counts_as_zero_unconditional_yield():
    """Severe ecology causing extinction must yield 0/N (not dropped from denominator)."""
    report, _subjects = pmod.run_pilot(
        n_origins=2,
        horizon_ticks=512,
        sample_horizons=[0, 512],
        sample_size=2,
        backend="cpu",
        batch_width=2,
        workers=1,
        ecology=dict(p_bad=0.95, uptake_base=6, carrying_base=16, growth_base=1, growth_variation=0, controller_cost=128),
        include_diagnostics=False,
    )
    active = report["arms"]["active"]
    assert active["unconditional_survival"]["assigned"] == 2
    assert active["unconditional_generalization"]["assigned"] == 2
    assert active["unconditional_generalization"]["hits"] == 0
    assert active["unconditional_generalization"]["rate"] == 0.0
    assert active["unconditional_generalization"]["missing"] == 0
    assert active["unconditional_survival"]["hits"] == 0


def test_living_assay_constant_stock_matched_states_and_separation():
    """Verify 3x3 living assay separates exploration/update/retention/application/benefit."""
    # Positive 1-row self-loop control (<=6 rows) separates detached success from embodied benefit.
    pos_res = la.evaluate_subject_living_matrix(la.make_known_positive_reference())
    assert pos_res["rows"] == 1 and pos_res["rows"] <= MAX_ROWS
    assert pos_res["diagnostic_only"] is True
    for mode in la.EXPOSURE_MODES:
        for geom in la.SCHEDULE_GEOMETRIES:
            cell = pos_res["matrix"][mode][geom]
            assert cell["constant_stock"] == la.CONSTANT_STOCK
            assert set(cell.keys()) >= {"exploration", "update", "retention", "application", "physical_benefit"}
            assert cell["physical_benefit"]["scheduled_opportunities"] > 0
            assert 0.0 <= cell["physical_benefit"]["accuracy_over_scheduled_opportunities"] <= 1.0
    # 1-row self-loop retains across odd (7) & even (10) blanks and shifts middle cue under forced_gather.
    assert pos_res["matrix"]["forced_gather"]["ABA"]["retention"]["all_gaps_sign_preserved"] is True
    assert pos_res["matrix"]["forced_gather"]["BAB"]["retention"]["all_gaps_sign_preserved"] is True
    assert pos_res["separated_contrasts_reversal_mean"]["forced_minus_scrambled_middle_acc"] >= 0.25
    assert pos_res["detached_success"] is True
    # Under fixed linear slope=7, anchor reversal on {-1, +1} fails so it is NOT mislabeled embodied_learning.
    assert pos_res["embodied_learning"] is False

    # Diagnostic 1-step adaptive reference WITHOUT initial gather bias is exploration-blocked.
    policy_no_explore = rev02.native_policy_weights(slope=0, other_bias=-32)
    dummy_no_explore = {
        "uid": 41,
        "generation_depth": 1,
        "native_policy_weights": policy_no_explore,
        "sixrow_weights": {"rows": 1, "summed_genes": [0] * 10},
        "physiology": {"energy": 96, "health": 80},
        "age": 0,
    }
    blocked_res = la.evaluate_subject_living_matrix({
        "arm": "adaptive",
        "origin": 1,
        "tick": 10,
        "stratum": "diagnostic_adaptive_no_explore",
        "diagnostic_only": True,
        "agent": dummy_no_explore,
    })
    assert blocked_res["detached_success"] is True
    assert blocked_res["embodied_learning"] is False
    assert blocked_res["learning_class"] == "detached_only_exploration_blocked"

    # Diagnostic 1-step adaptive reference WITH initial gather bias achieves full embodied learning.
    policy = rev02.native_policy_weights(slope=0, other_bias=-32)
    policy[16 * la.GATHER + 0] = 1  # feature 0 is bias=32 -> initial exploration before first feedback
    dummy_agent = {
        "uid": 42,
        "generation_depth": 1,
        "native_policy_weights": policy,
        "sixrow_weights": {"rows": 1, "summed_genes": [0] * 10},
        "physiology": {"energy": 96, "health": 80},
        "age": 0,
    }
    adapt_res = la.evaluate_subject_living_matrix({
        "arm": "adaptive",
        "origin": 1,
        "tick": 10,
        "stratum": "diagnostic_adaptive",
        "diagnostic_only": True,
        "agent": dummy_agent,
    })
    assert adapt_res["detached_success"] is True
    assert adapt_res["embodied_learning"] is True
    assert adapt_res["learning_class"] == "embodied_learning"
    assert adapt_res["separated_contrasts_reversal_mean"]["voluntary_minus_scrambled_net_energy"] > 0

    # Baseline zero-readout cannot pass either detached or embodied learning.
    base_res = la.evaluate_subject_living_matrix({
        "arm": "baseline",
        "origin": 1,
        "tick": 10,
        "stratum": "control_baseline",
        "diagnostic_only": False,
        "agent": dummy_agent,
    })
    assert base_res["detached_success"] is False
    assert base_res["embodied_learning"] is False
    assert base_res["learning_class"] == "none"


def test_living_assay_probe_snapshot_immutability():
    """Disposable cue & sham/reset probes must never mutate parent physical or hidden state."""
    adapter = la._make_subject_adapter(la.make_known_positive_reference())
    phys = la.make_initial_physical_state(energy=77, health=55, stock=la.CONSTANT_STOCK)
    phys_before = dict(phys)
    h = [512]
    probe = la._probe_matched_snapshot(adapter, phys, h, true_polarity=1, constant_stock=la.CONSTANT_STOCK)
    assert phys == phys_before
    assert h == [512]
    assert probe["stock"] == la.CONSTANT_STOCK
    assert probe["sham"]["actions"] == [0, 5, 5]
    assert probe["reset"]["actions"] == [0, 0, 5]
    assert probe["sham"]["middle_correct"] is True
    assert probe["reset"]["middle_correct"] is False
