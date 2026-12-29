"""Tests for Step 5 native <=6-row confidence evaluation (native_energy ONLY)."""
from __future__ import annotations

from pathlib import Path
import pytest

from examples.research.duet.eimf import native_confidence as nc
from examples.research.duet.sixrow import contract as sixrow_contract
from tools.release import privacy_guard


def _make_evolved_fixture_agent(
    *,
    uid: int,
    origin: int,
    arm: str,
    stratum: str,
    self_connections: bool,
    strand_a: list[int],
    size_a: int,
    strand_b: list[int] | None = None,
    size_b: int | None = None,
    policy_weights: list[int] | None = None,
) -> dict:
    sb = [0] * nc.OFFSETS[size_a] if strand_b is None else strand_b
    sz_b = size_a if size_b is None else size_b
    rows = max(size_a, sz_b)
    net = nc.express_native_net(strand_a, sb, size_a, sz_b, self_connections=self_connections)
    return {
        "arm": arm,
        "origin": origin,
        "origin_stratum": stratum,
        "agent": {
            "uid": uid,
            "generation_depth": 5,
            "native_policy_weights": nc._neutral_native_policy_weights() if policy_weights is None else policy_weights,
            "sixrow_weights": {
                "rows": rows,
                "strand_a": strand_a,
                "strand_b": sb,
                "strand_a_size": size_a,
                "strand_b_size": sz_b,
                "diag": net["diag"],
                "self_connections": self_connections,
            },
        },
    }


def test_native_input_and_diagnostic_isolation() -> None:
    baselines = nc.build_diagnostic_baselines()
    assert tuple(baselines.keys()) == nc.BASELINE_NAMES
    for name, spec in baselines.items():
        assert spec["classification"] == "diagnostic_only"
        assert spec["inside_evolving_population"] is False
        assert spec["evolved_through_selection"] is False
        assert spec["execution_authority"] is False
        assert spec["input_mode"] == "native_energy"
        assert spec["externally_supplied_computation"] is False
        assert spec["native_sensors_unchanged"] is True
        assert spec["zero_external_tables"] is True
        assert 1 <= spec["rows"] <= 6
        if name == "native_2row_energy_diff":
            assert spec["self_connections_required"] is False
            assert spec["representable_under_self_connections_false"] is True
            assert spec["diag"] == [0, 0]
        else:
            assert spec["self_connections_required"] is True
            assert spec["representable_under_self_connections_false"] is False
            assert any(d != 0 for d in spec["diag"])
            with pytest.raises(ValueError):
                sixrow_contract.validate_positive_control(
                    spec["control"], self_connections=False, input_mode="native_energy"
                )
        val = sixrow_contract.validate_positive_control(
            spec["control"], self_connections=True, input_mode="native_energy"
        )
        assert val["representable"] is True

    # Native W32 features preserve scent formula on feature[8], never 16 * cue.
    feats = nc.native_w32_features(energy=96, health=80, resource=64, scent=0, waste=0, age=0, uid=1, tick=0)
    assert feats[0] == 32
    assert feats[8] == -16
    assert nc.native_w32_features(energy=96, scent=80)[8] == 4


def test_baseline_physics_and_hysteresis_vs_artifacts() -> None:
    report = nc.run_study(panels=104, base_seed=2026122911)
    assert report["schema"] == nc.SCHEMA
    assert report["input_mode"] == "native_energy"
    assert report["externally_supplied_computation"] is False
    assert report["native_sensors_unchanged"] is True
    assert report["experimental_status"] == "unqualified"
    assert report["erg_commissioned"] is False
    assert report["cic_cancellation_theorem"]["holds_for_all_post_startup_steps"] is True
    assert report["cic_cancellation_theorem"]["never_clipped_at_1023"] is True

    b = report["diagnostic_baselines"]

    # 1. 2-row energy-diff: accurate on consistent & reverses in 1 tick, ZERO glitch resistance.
    d_rc = b["native_2row_energy_diff"]["regimes"]["repeated_consistent"]["native_7action"]
    d_sc = b["native_2row_energy_diff"]["regimes"]["single_contradiction"]["native_7action"]
    d_su = b["native_2row_energy_diff"]["regimes"]["sustained_contradiction"]["native_7action"]
    assert d_rc["mean_accuracy"] == pytest.approx(1.0)
    assert d_rc["trivial_constant_artifact"] is False
    assert d_sc["established_glitch_resisted"] == 0
    assert d_sc["established_glitch_denominator"] == 104
    assert d_su["sustained_reversal_count"] == 104
    assert d_su["mean_reversal_latency_ticks"] == pytest.approx(1.0)

    # 2. 1-row diag=+1 accumulator: DC-offset saturation artifact on living E_t > 0.
    a_rc = b["native_1row_diag_accumulator"]["regimes"]["repeated_consistent"]["native_7action"]
    a_su = b["native_1row_diag_accumulator"]["regimes"]["sustained_contradiction"]["native_7action"]
    assert a_rc["good_patch_accuracy"] == pytest.approx(1.0)
    assert a_rc["spoiled_patch_accuracy"] == pytest.approx(0.0)
    assert a_rc["trivial_constant_artifact"] is True
    assert a_su["pos_to_neg_sustained"] == 0
    assert a_su["bidirectional_reversal"] is False

    # 3. 1-row diag=-1 alternator: even/odd tick-parity artifact on spoiled patches.
    alt_rc = b["native_1row_diag_alternator"]["regimes"]["repeated_consistent"]["native_7action"]
    alt_su = b["native_1row_diag_alternator"]["regimes"]["sustained_contradiction"]["native_7action"]
    assert alt_rc["good_patch_accuracy"] == pytest.approx(1.0)
    assert 0.40 <= alt_rc["spoiled_patch_accuracy"] <= 0.65
    assert alt_su["bidirectional_reversal"] is False

    # 4. 6-row CIC sliding delta hysteresis: resists all single glitches & reverses in 3 ticks.
    h_rc = b["native_multi_row_hysteresis"]["regimes"]["repeated_consistent"]["native_7action"]
    h_sc = b["native_multi_row_hysteresis"]["regimes"]["single_contradiction"]["native_7action"]
    h_su = b["native_multi_row_hysteresis"]["regimes"]["sustained_contradiction"]["native_7action"]
    assert h_rc["mean_accuracy"] == pytest.approx(1.0)
    assert h_sc["established_glitch_denominator"] == 104
    assert h_sc["established_glitch_resisted"] == 104
    assert h_sc["bidirectional_glitch_resistance"] is True
    assert h_su["sustained_reversal_count"] == 104
    assert h_su["bidirectional_reversal"] is True
    assert h_su["mean_reversal_latency_ticks"] == pytest.approx(3.0)

    # Diagnostic potential != evolved claim.
    assert report["verdict"]["diagnostic_potential_only"] is True
    assert report["verdict"]["evolved_confidence_demonstrated"] is False
    assert report["verdict"]["evolved_learning_or_intelligence_claimed"] is False
    assert report["verdict"]["evolved_capability_verdict"] == "not_evaluated_no_evolved_handoff"


def test_evolved_handoff_comparison_and_hash_separation() -> None:
    baselines = nc.build_diagnostic_baselines()
    hyst_sa = baselines["native_multi_row_hysteresis"]["control"]["strand_a"]
    diff_sa = baselines["native_2row_energy_diff"]["control"]["strand_a"]
    acc_sa = baselines["native_1row_diag_accumulator"]["control"]["strand_a"]

    handoff = {
        "schema": "fixture.handoff.v1",
        "input_mode": "native_energy",
        "n_origins": 4,
        "horizon_ticks": 512,
        "self_connections_true": {
            "strata": {
                "surviving": [
                    _make_evolved_fixture_agent(
                        uid=101, origin=11, arm="active", stratum="surviving",
                        self_connections=True, strand_a=hyst_sa, size_a=6,
                    ),
                ],
                "random_protected": [
                    _make_evolved_fixture_agent(
                        uid=102, origin=12, arm="active", stratum="random_protected",
                        self_connections=True, strand_a=acc_sa, size_a=1,
                    ),
                ],
                "extinct": [{"origin": 13, "alive": False}],
            },
        },
        "self_connections_false": {
            "strata": {
                "surviving": [
                    _make_evolved_fixture_agent(
                        uid=201, origin=11, arm="active", stratum="surviving",
                        self_connections=False, strand_a=diff_sa, size_a=2,
                    ),
                ],
                "extinct": [],
            },
        },
    }

    r1 = nc.run_study(handoff=handoff, panels=100, base_seed=2026122917)
    r2 = nc.run_study(handoff=handoff, panels=100, base_seed=2026122917)

    # Deterministic scientific_sha256 separated from execution_metadata.
    assert r1["scientific_sha256"] == r2["scientific_sha256"]
    assert r1["sha256"] == r1["scientific_sha256"]
    assert "execution_metadata" not in r1["verdict"]
    assert r1["execution_metadata"]["timing_excluded_from_scientific_sha256"] is True

    # Verify strict separation of extinct origins and strata accounting.
    et = r1["evolved_comparison"]["self_connections_true_summary"]
    ef = r1["evolved_comparison"]["self_connections_false_summary"]
    assert et["n_agents"] == 2
    assert et["diag_nonzero_count"] == 2
    assert et["origin_counts"]["extinct_no_living_descendant"] == 1
    assert ef["n_agents"] == 1
    assert ef["diag_nonzero_count"] == 0
    assert ef["qualifying_native_confidence_count"] == 0
    # Verify non-empty paired delta and counterexample recording of constant evolved agent.
    assert r1["evolved_comparison"]["paired_delta_true_minus_false"] is not None
    assert any(c["kind"] == "evolved_diag_nonzero_but_constant_behavior" for c in r1["counterexamples"])

    # Reject non-native handoff input_mode fail-closed.
    with pytest.raises(ValueError, match="native_energy"):
        nc.load_evolved_handoff({"input_mode": "external_signed_evidence"})

    # Reject < 100 panels fail-closed.
    with pytest.raises(ValueError):
        nc.run_study(panels=50)

    # Reject mismatched diag inside self_connections=False handoff.
    bad_handoff = {
        "input_mode": "native_energy",
        "self_connections_false": [
            {
                "arm": "active",
                "origin": 1,
                "agent": {
                    "uid": 9,
                    "native_policy_weights": nc._neutral_native_policy_weights(),
                    "sixrow_weights": {
                        "rows": 1,
                        "strand_a": acc_sa,
                        "strand_b": [0] * nc.OFFSETS[1],
                        "strand_a_size": 1,
                        "strand_b_size": 1,
                        "diag": [1],
                        "self_connections": False,
                    },
                },
            }
        ],
    }
    with pytest.raises(ValueError, match="diag"):
        nc.load_evolved_handoff(bad_handoff)

    # Verify flat eiel.sixrow_1024_handoff.v1 schema + main_trajectories accounting + max_per_bucket.
    flat_handoff = {
        "schema_version": "eiel.sixrow_1024_handoff.v1",
        "input_mode": "native_energy",
        "n_origins": 2,
        "horizon_ticks": 4096,
        "main_trajectories": [
            {"origin": 11, "protected": True, "extinct_terminal_true": False, "extinct_terminal_false": True},
            {"origin": 12, "protected": False, "extinct_terminal_true": True, "extinct_terminal_false": True},
        ],
        "sampled_descendants": [
            {
                "origin": 11,
                "origin_cohort": "main_4096",
                "origin_stratum": "surviving_top",
                "sample_stratum": "top_energy",
                "sample_tick": 4096,
                "protected": True,
                "extinct": False,
                "alive_at_sample": True,
                "self_connections": True,
                "rows": 1,
                "strand_a": acc_sa,
                "strand_b": [0] * nc.OFFSETS[1],
                "strand_a_size": 1,
                "strand_b_size": 1,
                "diag": [1],
                "uid": 501,
                "ancestry": {"generation_depth": 7},
                "native_policy_weights": nc._neutral_native_policy_weights(),
            },
            {
                "origin": 12,
                "origin_cohort": "main_4096",
                "origin_stratum": "extinct",
                "sample_stratum": "top_energy",
                "sample_tick": 512,
                "protected": False,
                "extinct": True,
                "alive_at_sample": True,
                "self_connections": False,
                "rows": 2,
                "strand_a": diff_sa,
                "strand_b": [0] * nc.OFFSETS[2],
                "strand_a_size": 2,
                "strand_b_size": 2,
                "diag": [0, 0],
                "uid": 502,
                "ancestry": {"generation_depth": 3},
                "native_policy_weights": nc._neutral_native_policy_weights(),
            },
        ],
    }
    loaded = nc.load_evolved_handoff(flat_handoff, max_per_bucket=1, sample_seed=99)
    assert loaded["origin_counts_true"]["surviving_origins"] == 1
    assert loaded["origin_counts_true"]["extinct_origins"] == 1
    assert loaded["origin_counts_true"]["random_protected_origins"] == 1
    assert loaded["origin_counts_false"]["extinct_origins"] == 2
    assert len(loaded["self_connections_true"]) == 1
    assert len(loaded["self_connections_false"]) == 1


def test_privacy_clean() -> None:
    repo = Path(__file__).resolve().parents[4]
    for rel in (
        "examples/research/duet/eimf/native_confidence.py",
        "examples/research/duet/eimf/test_native_confidence.py",
    ):
        data = (repo / rel).read_bytes()
        assert privacy_guard.content_findings(rel, data) == []
