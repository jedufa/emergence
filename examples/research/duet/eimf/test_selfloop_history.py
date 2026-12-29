"""Unit tests for EIMF Step 2 self-connection evolutionary history and motif extraction."""
from __future__ import annotations

import pytest

from examples.research.duet.eimf import selfloop_history as sh
from examples.research.duet.eimf.records import unseal


def _make_weights(
    rows: int,
    edits: list[tuple[int, int]],
    *,
    self_connections: bool = True,
    marks_a: list[int] | None = None,
    marks_b: list[int] | None = None,
) -> dict:
    width = sh.OFFSETS[rows]
    sa = [0] * width
    sb = [0] * width
    for idx, val in edits:
        sa[idx] = val
    diag = [sh._sign(sa[sh.link_locus(i, i)] + sb[sh.link_locus(i, i)]) if self_connections else 0 for i in range(rows)]
    out: dict = {
        "rows": rows,
        "strand_a": sa,
        "strand_b": sb,
        "strand_a_size": rows,
        "strand_b_size": rows,
        "diag": diag,
        "self_connections": self_connections,
    }
    if marks_a is not None:
        out["marks_a"] = marks_a
    if marks_b is not None:
        out["marks_b"] = marks_b
    return out


def _make_compact_handoff() -> dict:
    # Alternating 1-row diag=-1 circuit (exact closed-form candidate matching donor 169945 structure).
    alt_w = _make_weights(
        1,
        [
            (sh.input_locus(0), -1),
            (sh.link_locus(0, 0), -1),
            (sh.motor_locus(0, 5), 2),
            (sh.motor_locus(0, 0), -2),
        ],
        self_connections=True,
    )
    # 1-row damped diag=+1 circuit.
    damp_w = _make_weights(
        1,
        [
            (sh.input_locus(0), 1),
            (sh.link_locus(0, 0), 1),
            (sh.motor_locus(0, 5), 1),
            (sh.motor_locus(0, 0), -1),
        ],
        self_connections=True,
    )
    # 3-row cascade through diagonal row 1 with silent_copy mark on grown row 2 (index >= init_rows=2).
    diag2_site = sh.link_locus(2, 2)
    marks = [0, 0, 0]
    marks[diag2_site >> 5] |= 1 << (diag2_site & 31)
    casc_w = _make_weights(
        3,
        [
            (sh.input_locus(0), 1),
            (sh.link_locus(1, 0), 1),
            (sh.link_locus(1, 1), -1),
            (sh.link_locus(2, 1), 1),
            (sh.link_locus(2, 2), 1),
            (sh.motor_locus(2, 5), 1),
            (sh.motor_locus(2, 0), -1),
        ],
        self_connections=True,
        marks_a=marks,
        marks_b=[0, 0, 0],
    )
    # 2-row False-arm feedforward circuit.
    ff_w = _make_weights(
        2,
        [
            (sh.input_locus(0), 1),
            (sh.input_locus(1), 1),
            (sh.link_locus(1, 0), -1),
            (sh.motor_locus(1, 5), 1),
            (sh.motor_locus(1, 0), -1),
        ],
        self_connections=False,
    )

    def _world(origin: int, sc: bool, surv: bool, ne_scale: int, diag_base: int) -> dict:
        traj = []
        for t in (0, 256, 512, 1024):
            alive = 0 if (not surv and t >= 512) else 100
            da = 0 if (not sc or alive == 0) else (diag_base if t == 0 else min(alive, diag_base + t // 16))
            traj.append({
                "tick": t,
                "alive": alive,
                "extinct": (alive == 0),
                "births": t // 4 + (50 if (sc and t >= 512 and surv) else 0),
                "deaths": t // 5,
                "decisions": max(1, alive * (t + 1) // 10),
                "rests": 10,
                "moves": 20,
                "paid": 5,
                "gathers": 40,
                "good_gathers": 30 if (sc and t >= 512) else 20,
                "bad_gathers": 10 if (sc and t >= 512) else 20,
                "intake_sum": ne_scale + (400 if (sc and t >= 512) else 0),
                "max_gen_depth": t // 64,
                "diag_nonzero_agents": da,
                "diag_pos_edges": da,
                "diag_neg_edges": da if t >= 256 else 0,
                "diag_copies": (t // 64) if (sc and t >= 256) else 0,
                "lag7_hidden_delta": (t * 2) if (sc and t >= 256) else 0,
                "lag7_action_delta": t if (sc and t >= 512) else 0,
            })
        return {
            "origin": origin,
            "self_connections": sc,
            "horizon_ticks": 1024,
            "alive": traj[-1]["alive"],
            "extinct": traj[-1]["extinct"],
            "births": traj[-1]["births"],
            "intake_sum": traj[-1]["intake_sum"],
            "decisions": traj[-1]["decisions"],
            "rests": traj[-1]["rests"],
            "moves": traj[-1]["moves"],
            "paid": traj[-1]["paid"],
            "good_gathers": traj[-1]["good_gathers"],
            "bad_gathers": traj[-1]["bad_gathers"],
            "trajectory": traj,
        }

    worlds = [
        _world(101, False, True, 800, 0),
        _world(101, True, True, 1200, 20),
        _world(102, False, False, 300, 0),
        _world(102, True, True, 900, 0),  # acquires diag after t=0!
        _world(103, False, True, 400, 0),
        _world(103, True, True, 450, 10),
        _world(104, False, False, 100, 0),
        _world(104, True, False, 120, 5),
    ]
    ext_worlds = [
        {
            "origin": 101,
            "self_connections": False,
            "horizon_ticks": 2048,
            "trajectory": [
                {"tick": 1024, "alive": 80, "extinct": False, "births": 200, "intake_sum": 800, "decisions": 100, "rests": 10, "moves": 20, "paid": 5, "good_gathers": 20, "bad_gathers": 20, "diag_nonzero_agents": 0},
                {"tick": 2048, "alive": 60, "extinct": False, "births": 300, "intake_sum": 1000, "decisions": 200, "rests": 20, "moves": 30, "paid": 10, "good_gathers": 25, "bad_gathers": 25, "diag_nonzero_agents": 0},
            ],
        },
        {
            "origin": 101,
            "self_connections": True,
            "horizon_ticks": 2048,
            "trajectory": [
                {"tick": 1024, "alive": 100, "extinct": False, "births": 350, "intake_sum": 1500, "decisions": 100, "rests": 10, "moves": 20, "paid": 5, "good_gathers": 35, "bad_gathers": 10, "diag_nonzero_agents": 95, "diag_pos_edges": 50, "diag_neg_edges": 45, "diag_copies": 20, "lag7_hidden_delta": 500, "lag7_action_delta": 120},
                {"tick": 2048, "alive": 110, "extinct": False, "births": 650, "intake_sum": 2400, "decisions": 200, "rests": 20, "moves": 30, "paid": 10, "good_gathers": 45, "bad_gathers": 8, "diag_nonzero_agents": 110, "diag_pos_edges": 60, "diag_neg_edges": 50, "diag_copies": 50, "lag7_hidden_delta": 1400, "lag7_action_delta": 310},
            ],
        },
    ]
    sampled = [
        {"origin": 101, "self_connections": True, "tick": 512, "extinct": False, "stratum": "surviving", "world_net_energy": 1200, "uid": 501, "generation_depth": 8, "age": 40, "sixrow_weights": alt_w},
        {"origin": 102, "self_connections": True, "tick": 512, "extinct": False, "stratum": "ordinary", "world_net_energy": 900, "uid": 502, "generation_depth": 6, "age": 30, "sixrow_weights": casc_w},
        {"origin": 103, "self_connections": True, "tick": 512, "extinct": False, "stratum": "low_ranked", "world_net_energy": 450, "uid": 503, "generation_depth": 4, "age": 20, "sixrow_weights": damp_w},
        {"origin": 104, "self_connections": True, "tick": 256, "extinct": True, "stratum": "extinct", "world_net_energy": 120, "uid": 504, "generation_depth": 2, "age": 12, "sixrow_weights": alt_w},
        {"origin": 101, "self_connections": False, "tick": 512, "extinct": False, "stratum": "surviving", "world_net_energy": 800, "uid": 601, "generation_depth": 5, "age": 25, "sixrow_weights": ff_w},
    ]
    ablation = {
        "fork_tick": 512,
        "post_fork_ticks": 512,
        "per_origin": [
            {"origin": 101, "intact_minus_ablated_survival": 1, "intact_minus_ablated_net_energy": 500, "intact_minus_ablated_births": 20, "intact_minus_ablated_post_fork_ticks": 120, "intact_minus_ablated_spoiled_gather_rate": -0.1, "intact_minus_flipped_net_energy": 400},
            {"origin": 102, "intact_minus_ablated_survival": 0, "intact_minus_ablated_net_energy": 200, "intact_minus_ablated_births": 5, "intact_minus_ablated_post_fork_ticks": 0, "intact_minus_ablated_spoiled_gather_rate": -0.05, "intact_minus_flipped_net_energy": 150},
            {"origin": 103, "intact_minus_ablated_survival": 0, "intact_minus_ablated_net_energy": -80, "intact_minus_ablated_births": -2, "intact_minus_ablated_post_fork_ticks": 0, "intact_minus_ablated_spoiled_gather_rate": 0.02, "intact_minus_flipped_net_energy": -40},
        ],
    }
    return {
        "input_mode": "native_energy",
        "init_rows": 2,
        "protected_origins": [102, 104],
        "worlds": worlds,
        "extended_worlds": ext_worlds,
        "sampled_descendants": sampled,
        "causal_ablation": ablation,
    }


def test_motif_taxonomy_and_motor_structure() -> None:
    cases = [
        ("no_rows", _make_weights(0, [], self_connections=True)),
        ("no_diag_feedforward", _make_weights(2, [(sh.input_locus(0), 1), (sh.link_locus(1, 0), 1), (sh.motor_locus(1, 5), 1)], self_connections=False)),
        ("dormant_diag_no_io", _make_weights(1, [(sh.link_locus(0, 0), 1)], self_connections=True)),
        ("damped_1row_pos", _make_weights(1, [(sh.input_locus(0), 1), (sh.link_locus(0, 0), 1), (sh.motor_locus(0, 5), 2), (sh.motor_locus(0, 0), -1)], self_connections=True)),
        ("alternating_1row_neg", _make_weights(1, [(sh.input_locus(0), -1), (sh.link_locus(0, 0), -1), (sh.motor_locus(0, 5), 1), (sh.motor_locus(0, 0), -2)], self_connections=True)),
        ("multi_diag_same_sign_pos", _make_weights(2, [(sh.input_locus(0), 1), (sh.link_locus(0, 0), 1), (sh.motor_locus(0, 5), 1), (sh.input_locus(1), 1), (sh.link_locus(1, 1), 1), (sh.motor_locus(1, 0), -1)], self_connections=True)),
        ("multi_diag_same_sign_neg", _make_weights(2, [(sh.input_locus(0), 1), (sh.link_locus(0, 0), -1), (sh.motor_locus(0, 5), 1), (sh.input_locus(1), 1), (sh.link_locus(1, 1), -1), (sh.motor_locus(1, 0), -1)], self_connections=True)),
        ("multi_diag_mixed", _make_weights(2, [(sh.input_locus(0), 1), (sh.link_locus(0, 0), 1), (sh.motor_locus(0, 5), 1), (sh.input_locus(1), 1), (sh.link_locus(1, 1), -1), (sh.motor_locus(1, 0), -1)], self_connections=True)),
        ("cascade_into_diag", _make_weights(2, [(sh.input_locus(0), 1), (sh.link_locus(1, 0), 1), (sh.link_locus(1, 1), 1), (sh.motor_locus(1, 5), 1)], self_connections=True)),
        ("cascade_out_of_diag", _make_weights(2, [(sh.input_locus(0), 1), (sh.link_locus(0, 0), -1), (sh.link_locus(1, 0), 1), (sh.motor_locus(1, 5), 1)], self_connections=True)),
        ("cascade_through_diag", _make_weights(3, [(sh.input_locus(0), 1), (sh.link_locus(1, 0), 1), (sh.link_locus(1, 1), -1), (sh.link_locus(2, 1), 1), (sh.motor_locus(2, 5), 1)], self_connections=True)),
    ]
    for expected, weights in cases:
        m = sh.classify_motif(sh.express_sixrow_circuit(weights))
        assert m["motif"] == expected, f"expected {expected}, got {m['motif']}"

    damped = sh.classify_motif(sh.express_sixrow_circuit(cases[3][1]))
    assert damped["motor_structure"]["diag_gather_minus_rest"] == 3


def test_fail_closed_validation_and_net_energy_no_double_count() -> None:
    with pytest.raises(ValueError):
        sh.express_sixrow_circuit({"rows": 7, "self_connections": True, "summed_genes": [0] * 120})
    with pytest.raises(ValueError):
        w = _make_weights(1, [(sh.link_locus(0, 0), 1)], self_connections=True)
        w["diag"] = [0]  # contradicts strand allele
        sh.express_sixrow_circuit(w)
    with pytest.raises(ValueError):
        sh.normalize_handoff({"input_mode": "external_signed_evidence"})

    # Exact W32 net energy: intake - moves - paid - (decisions - rests) (NO extra -gathers!)
    ne = sh._net_energy({"intake_sum": 100, "moves": 10, "paid": 5, "decisions": 50, "rests": 10, "gathers": 25})
    assert ne == 45.0

    # Exact binomial sign test handles n >= 1024 without float overflow.
    assert sh._binom_cdf_tail(512, 1024) == 1.0
    assert sh._binom_cdf_tail(0, 1024) == 2.0**-1023
    assert 0.0 < sh._binom_cdf_tail(550, 1024) < 0.05


def test_full_compact_analysis_and_hash_separation() -> None:
    handoff = _make_compact_handoff()
    res_a = sh.analyze_handoff(handoff, max_symbolic_per_stratum=2)
    res_b = sh.analyze_handoff(handoff, max_symbolic_per_stratum=2)

    assert res_a["schema"] == sh.SCHEMA
    assert res_a["input_mode"] == "native_energy"
    assert res_a["externally_supplied_computation"] is False
    assert res_a["native_sensors_unchanged"] is True
    assert res_a["execution_authority"] is False
    assert res_a["max_rows"] == 6
    assert res_a["scientific_sha256"] == res_b["scientific_sha256"]
    assert res_a["sha256"] == res_a["scientific_sha256"]
    assert res_a["execution_metadata"]["elapsed_seconds"] != res_b["execution_metadata"]["elapsed_seconds"]
    assert res_a["execution_metadata_sha256"] != res_b["execution_metadata_sha256"]
    assert unseal(res_a["envelope"], "selfloop-history")["scientific_sha256"] == res_a["scientific_sha256"]

    # First appearance tracks t=0 standing variation AND post-t0 acquisition AND silent_copy mark on grown row 2!
    fa = res_a["first_appearance"]
    assert fa["tick_0_standing_variation"]["origins_with_nonzero_diag_at_t0"] == 3
    assert fa["tick_0_standing_variation"]["origins_acquiring_diag_after_t0"] == 1
    assert fa["origin_mechanism_provenance"]["grown_rows_ge_init_rows"]["silent_copy_marked"] == 1

    # Longitudinal alignment includes main + extended 8192-shape panel.
    wb = res_a["when_beneficial"]
    assert [r["tick"] for r in wb["main_panel"]["horizons"]] == [0, 256, 512, 1024]
    assert [r["tick"] for r in wb["extended_panel"]["horizons"]] == [1024, 2048]
    assert wb["main_panel"]["onset_alignment"]["earliest_diag_present_tick"] == 0
    assert wb["main_panel"]["onset_alignment"]["earliest_lag7_action_delta_tick"] == 512

    # Lineage spread retains all 4 strata, motif-level ablation, and counterexample origin 103.
    sp = res_a["lineage_spread_and_motifs"]
    assert set(sp["motif_by_stratum"].keys()) == set(sh.STRATA)
    assert sp["ablation_counterexample_count"] == 1
    assert sp["ablation_counterexamples"][0]["origin"] == 103
    assert "alternating_1row_neg" in sp["ablation_impact_by_motif"]

    # Symbolic extraction via archive_investigator recovers exact alternating closed form on 1-row diag=-1.
    ext = res_a["symbolic_extractions"]["extractions"]
    alt_ext = [e for e in ext if e["motif"] == "alternating_1row_neg"][0]
    assert alt_ext["classification"] == "exact_identity"
    assert alt_ext["step_fit"]["b"] == "-1"
    assert alt_ext["closed_form"]["expression"] == "h(2k) = 9k - 16g"
    assert alt_ext["rival_summary"]["winner"] == "alternating_parity"
