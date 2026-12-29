"""Unit tests for EIMF Step 4 functional memory investigation on native_energy."""
from __future__ import annotations

import pytest

from examples.research.duet.eimf import functional_memory as fm
from examples.research.duet.eimf import selfloop_history as sh
from examples.research.duet.eimf.records import unseal


def _make_policy(gather_e_bias: int = 0, rest_bias: int = 0, gather_bias: int = 4) -> list[int]:
    w = [0] * (fm.ACTIONS * fm.FEATURES)
    w[0 * fm.FEATURES + 0] = rest_bias
    w[5 * fm.FEATURES + 0] = gather_bias
    w[5 * fm.FEATURES + 1] = gather_e_bias
    return w


def _make_weights(rows: int, edits: list[tuple[int, int]], *, self_connections: bool) -> dict:
    width = sh.OFFSETS[rows]
    sa = [0] * width
    sb = [0] * width
    for idx, val in edits:
        sa[idx] = val
    diag = [sh._sign(sa[sh.link_locus(i, i)]) if self_connections else 0 for i in range(rows)]
    return {
        "rows": rows,
        "strand_a": sa,
        "strand_b": sb,
        "strand_a_size": rows,
        "strand_b_size": rows,
        "diag": diag,
        "self_connections": self_connections,
    }


def _compact_handoff() -> dict:
    # 1-row alternating diag=-1 with gather/rest motor contrast
    alt_true = _make_weights(
        1,
        [
            (sh.input_locus(0), 1),
            (sh.link_locus(0, 0), -1),
            (sh.motor_locus(0, 5), 2),
            (sh.motor_locus(0, 0), -2),
        ],
        self_connections=True,
    )
    # 1-row damped diag=+1 with weak/silent motor
    silent_true = _make_weights(
        1,
        [
            (sh.input_locus(0), 1),
            (sh.link_locus(0, 0), 1),
        ],
        self_connections=True,
    )
    # 2-row j<i False control (strictly zero lag-7 hidden delta!)
    ff_false = _make_weights(
        2,
        [
            (sh.input_locus(0), 1),
            (sh.input_locus(1), 1),
            (sh.link_locus(1, 0), -1),
            (sh.motor_locus(1, 5), 2),
            (sh.motor_locus(1, 0), -2),
        ],
        self_connections=False,
    )
    return {
        "input_mode": "native_energy",
        "init_rows": 2,
        "protected_origins": [202],
        "sampled_descendants": [
            {
                "origin": 201,
                "self_connections": True,
                "tick": 1024,
                "extinct": False,
                "stratum": "surviving",
                "uid": 901,
                "generation_depth": 10,
                "age": 30,
                "sixrow_weights": alt_true,
                "native_policy_weights": _make_policy(rest_bias=0, gather_bias=0),
            },
            {
                "origin": 202,
                "self_connections": True,
                "tick": 1024,
                "extinct": False,
                "stratum": "ordinary",
                "uid": 902,
                "generation_depth": 6,
                "age": 20,
                "sixrow_weights": silent_true,
                "native_policy_weights": _make_policy(rest_bias=0, gather_bias=4),
            },
            {
                "origin": 203,
                "self_connections": False,
                "tick": 1024,
                "extinct": False,
                "stratum": "surviving",
                "uid": 903,
                "generation_depth": 8,
                "age": 25,
                "sixrow_weights": ff_false,
                "native_policy_weights": _make_policy(rest_bias=0, gather_bias=0),
            },
        ],
    }


def test_w32_movement_native_features_and_philox() -> None:
    # Exact W32 toroidal movement directions: 1=N, 2=E, 3=S, 4=W
    assert fm.movement_target(0, 1) == 31 * 32
    assert fm.movement_target(0, 2) == 1
    assert fm.movement_target(0, 3) == 32
    assert fm.movement_target(0, 4) == 31

    # features[8] is native scent / 4 - 16 (never external cue!)
    f = fm.native_features(energy=80, health=64, age=16, site=0, resource=40, scent=80, waste=8, tick=3)
    assert f[0] == 32
    assert f[8] == 4  # 80//4 - 16
    assert f[14] == 16  # odd tick

    # Philox determinism
    a = fm.counter_rng32((123, 1), 0x71CD29, 99, 0, 0)
    b = fm.counter_rng32((123, 1), 0x71CD29, 99, 0, 0)
    assert a == b
    assert 0 <= a <= 0xFFFFFFFF


def test_lag7_contrast_true_vs_false_and_hash_separation() -> None:
    handoff = _compact_handoff()
    res_a = fm.investigate_functional_memory(
        handoff,
        episodes=6,
        warmup_ticks=24,
        living_horizon=64,
        max_true_per_stratum=4,
        max_false_controls=4,
    )
    res_b = fm.investigate_functional_memory(
        handoff,
        episodes=6,
        warmup_ticks=24,
        living_horizon=64,
        max_true_per_stratum=4,
        max_false_controls=4,
    )

    assert res_a["schema"] == fm.SCHEMA
    assert res_a["input_mode"] == "native_energy"
    assert res_a["externally_supplied_computation"] is False
    assert res_a["native_sensors_unchanged"] is True
    assert res_a["execution_authority"] is False
    assert res_a["max_rows"] == 6
    assert res_a["verdict"]["verdict"] in fm.VERDICTS
    assert res_a["scientific_sha256"] == res_b["scientific_sha256"]
    assert res_a["sha256"] == res_a["scientific_sha256"]
    assert res_a["execution_metadata"]["elapsed_seconds"] != res_b["execution_metadata"]["elapsed_seconds"]
    assert res_a["execution_metadata_sha256"] != res_b["execution_metadata_sha256"]
    assert unseal(res_a["envelope"], "functional-memory")["scientific_sha256"] == res_a["scientific_sha256"]

    # Alternating diag=-1 has lag-7 hidden delta; silent motor has zero action change; 2-row j<i has zero lag-7 hidden delta!
    alt_org = [o for o in res_a["organisms_true"] if o["uid"] == 901][0]
    silent_org = [o for o in res_a["organisms_true"] if o["uid"] == 902][0]
    ff_org = [o for o in res_a["organisms_false"] if o["uid"] == 903][0]

    assert alt_org["disposable_counterfactuals"]["lag7_substitution"]["hidden_deltas"] > 0
    assert alt_org["negative_control_shuffled_regime"]["probes"] > 0
    assert silent_org["state_influences_behavior"] is False
    assert silent_org["classification"] == "no_state_effect"
    assert ff_org["disposable_counterfactuals"]["lag7_substitution"]["hidden_deltas"] == 0
    assert ff_org["disposable_counterfactuals"]["lag7_substitution"]["action_deltas"] == 0
    assert ff_org["living_continuation"]["arms"]["recent_2_only"]["action_divergence_mean"] == 0.0


def test_classification_and_verdict_boundaries() -> None:
    def _arm(lo: float, hi: float, eps: int = 12) -> dict:
        return {
            "episodes": eps,
            "net_energy_delta": {"ci95_low": lo, "ci95_high": hi},
            "spoiled_gather_avoidance_delta": {"ci95_low": 0.0, "ci95_high": 0.0},
            "survival_delta": {"ci95_low": 0.0, "ci95_high": 0.0},
        }

    assert fm.classify_organism_memory(any_action_change=False, living_summary={}) == "no_state_effect"
    assert fm.classify_organism_memory(
        any_action_change=True,
        living_summary={
            "reset_hidden_state": _arm(2.0, 8.0),
            "older_history_replaced": _arm(1.0, 5.0),
            "scrambled_history": _arm(-1.0, 2.0),
        },
    ) == "beneficial_functional_memory"
    assert fm.classify_organism_memory(
        any_action_change=True,
        living_summary={
            "reset_hidden_state": _arm(-8.0, -2.0),
            "older_history_replaced": _arm(-5.0, -1.0),
            "scrambled_history": _arm(-2.0, 1.0),
        },
    ) == "harmful_state_effect"
    assert fm.classify_organism_memory(
        any_action_change=True,
        living_summary={
            "reset_hidden_state": _arm(2.0, 8.0),
            "older_history_replaced": _arm(-5.0, -1.0),
            "scrambled_history": _arm(-2.0, 2.0),
        },
    ) == "neutral_state_effect"

    # Non-reset counterfactuals alone must NOT qualify as beneficial_functional_memory.
    assert fm.classify_organism_memory(
        any_action_change=True,
        living_summary={
            "reset_hidden_state": _arm(-2.0, 2.0),
            "older_history_replaced": _arm(2.0, 8.0),
            "scrambled_history": _arm(1.0, 5.0),
            "recent_2_only": _arm(-1.0, 2.0),
        },
    ) == "neutral_state_effect"

    # Verdict checks
    def _cohort(n: int, n_ben: int, n_harm: int, n_state: int, ci_lo: float, ci_hi: float) -> dict:
        return {
            "tested_organisms": n,
            "state_influences_behavior_count": n_state,
            "classifications": {
                "beneficial_functional_memory": n_ben,
                "harmful_state_effect": n_harm,
                "neutral_state_effect": max(0, n_state - n_ben - n_harm),
                "no_state_effect": n - n_state,
            },
            "beneficial_cp_bounds": {"interval": [0.4 if n_ben >= 5 else 0.0, 0.9 if n_ben else 0.2]},
            "pooled_living_continuation": {
                "reset_hidden_state": {"net_energy_delta_across_organisms": {"ci95_low": ci_lo, "ci95_high": ci_hi}},
                "scrambled_history": {"net_energy_delta_across_organisms": {"ci95_low": ci_lo, "ci95_high": ci_hi}},
                "older_history_replaced": {"net_energy_delta_across_organisms": {"ci95_low": ci_lo, "ci95_high": ci_hi}},
                "recent_2_only": {"net_energy_delta_across_organisms": {"ci95_low": ci_lo, "ci95_high": ci_hi}},
            },
        }

    assert fm._determine_verdict(_cohort(10, 6, 0, 10, 2.0, 9.0), _cohort(10, 0, 0, 4, -1.0, 1.0))["verdict"] == "demonstrated"
    assert fm._determine_verdict(_cohort(10, 2, 1, 8, -1.0, 4.0), _cohort(10, 0, 0, 4, -1.0, 1.0))["verdict"] == "observed"
    assert fm._determine_verdict(_cohort(10, 0, 5, 8, -8.0, -2.0), _cohort(10, 0, 0, 4, -1.0, 1.0))["verdict"] == "falsified"
    assert fm._determine_verdict(_cohort(10, 0, 0, 0, 0.0, 0.0), _cohort(10, 0, 0, 0, 0.0, 0.0))["verdict"] == "falsified"
    assert fm._determine_verdict(_cohort(10, 0, 1, 8, -2.0, 3.0), _cohort(10, 0, 0, 4, -1.0, 1.0))["verdict"] == "unresolved"


def test_fail_closed_validation() -> None:
    handoff = _compact_handoff()
    with pytest.raises(ValueError):
        fm.investigate_functional_memory(handoff, episodes=2)
    with pytest.raises(ValueError):
        fm.investigate_functional_memory(handoff, warmup_ticks=8)
    with pytest.raises(ValueError):
        fm.investigate_functional_memory(handoff, living_horizon=32)
    with pytest.raises(ValueError):
        fm.investigate_functional_memory({"input_mode": "external_signed_evidence"})
