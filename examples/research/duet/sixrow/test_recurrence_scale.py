"""Deterministic tests for 1,024-origin sixrow scaling and selective diagonal ablation."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import tempfile

import pytest

from examples.research.duet.sixrow import (
    contract as cp,
    recurrence_scale as rs,
    runner as sr,
)


def _cuda_available() -> bool:
    try:
        out = subprocess.run(["which", "nvcc"], capture_output=True, text=True, check=False)
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        return out.returncode == 0 and gpu.returncode == 0 and bool(gpu.stdout.strip())
    except FileNotFoundError:
        return False


CUDA_OK = _cuda_available()

_TEST_ECO = {
    "p_bad": 0.25,
    "good_marker_p_bad": 0.0,
    "cue_reliability": 1.0,
    "uncertainty_mode": "spatial",
    "block_ticks": 8,
    "uptake_base": 8,
    "movement_cost": 1,
    "carrying_base": 80,
    "carrying_variation": 15,
    "growth_base": 4,
    "growth_variation": 2,
    "wdl_damage": 0,
    "jungle_damage_threshold": 64,
    "eed_loss_shift": 5,
    "controller_cost": 1,
    "mutation_prob_per_1024": 64,
    "resize_prob_per_1024": 48,
    "uninformative_mode": "unrelated",
}


def test_fresh_origins_disjoint_and_stats():
    origins = rs.build_fresh_origins(1024)
    assert len(origins) == 1024
    assert len(set(origins)) == 1024
    wave2 = {1_300_000_003 + i * 1009 for i in range(256)}
    item4 = {1_400_000_009 + i * 1009 for i in range(64)}
    assert not (set(origins) & wave2)
    assert not (set(origins) & item4)

    prot_a = rs.select_random_subset(origins, 256, seed=rs.DEFAULT_PREREG_SEED, tag="protected")
    prot_b = rs.select_random_subset(origins, 256, seed=rs.DEFAULT_PREREG_SEED, tag="protected")
    assert len(prot_a) == 256
    assert prot_a == prot_b

    st10 = rs.exact_sign_test([1.0] * 10 + [0.0] * 3)
    assert st10["wins"] == 10 and st10["ties"] == 3 and st10["losses"] == 0
    assert abs(st10["p_two_sided"] - (2.0 / 1024.0)) < 1e-12

    st_tie = rs.exact_sign_test([0.0, 0.0, 0.0])
    assert st_tie["p_two_sided"] == 1.0

    # Log-domain branch (>1,022 nonzero pairs) must not overflow.
    st_big = rs.exact_sign_test([1.0] * 600 + [-1.0] * 500)
    assert 0.0 < st_big["p_two_sided"] < 0.01

    b1 = rs.paired_bootstrap_ci95([float(i) for i in range(10)], n_boot=300, seed=123)
    b2 = rs.paired_bootstrap_ci95([float(i) for i in range(10)], n_boot=300, seed=123)
    assert b1 == b2
    assert b1["ci95"][0] <= b1["mean"] <= b1["ci95"][1]


def test_selective_diag_fork_isolation_and_frozen_cpu_continuation():
    origins = [829_000_001, 829_001_010]
    horizon = 160
    fork_tick = 96
    post_fork = 64
    req_true = cp.make_request(
        origins=origins,
        horizon_ticks=horizon,
        arms=["active"],
        rows=6,
        init_rows=2,
        ecology=_TEST_ECO,
        self_connections=True,
        input_mode="native_energy",
        growth_mode="silent_copy",
        batch_width=2,
        dispatch_ticks=32,
        backend="cpu",
        workers=2,
        sample_horizons=[0, fork_tick],
        sample_size=2,
    )
    req_false = dict(req_true, self_connections=False)
    res_f = sr.run_sixrow_campaign(req_false, stop_at_tick=fork_tick, return_checkpoints=True)
    res_t = sr.run_sixrow_campaign(req_true, stop_at_tick=fork_tick, return_checkpoints=True)
    source = cp.source_sha256()

    # Negative check: selective diagonal edit must reject self_connections=False checkpoints.
    cfg_f = cp.pack_config(req_false, origins[0], "active")
    asg_f = cp.assignment_sha256(req_false, origins[0], "active")
    with pytest.raises(ValueError, match="self_connections=True"):
        rs.fork_checkpoint_diag_intervention(
            res_f["checkpoint_blobs"][(origins[0], "active")],
            source_digest=source,
            assignment_digest=asg_f,
            horizon_ticks=horizon,
            config_bytes=cfg_f,
            intervention="zero",
        )

    fork_ckpts = {o: res_t["checkpoint_blobs"][(o, "active")] for o in origins}
    total_nz_before = 0
    for o in origins:
        cfg_t = cp.pack_config(req_true, o, "active")
        asg_t = cp.assignment_sha256(req_true, o, "active")
        intact_blob = fork_ckpts[o]
        sham_blob, sham_info = rs.fork_checkpoint_diag_intervention(
            intact_blob, source_digest=source, assignment_digest=asg_t,
            horizon_ticks=horizon, config_bytes=cfg_t, intervention="sham",
        )
        assert sham_blob == intact_blob
        assert sham_info["bytes_changed"] == 0 and sham_info["forbidden_bytes_changed"] == 0

        zero_blob, zero_info = rs.fork_checkpoint_diag_intervention(
            intact_blob, source_digest=source, assignment_digest=asg_t,
            horizon_ticks=horizon, config_bytes=cfg_t, intervention="zero",
        )
        flip_blob, flip_info = rs.fork_checkpoint_diag_intervention(
            intact_blob, source_digest=source, assignment_digest=asg_t,
            horizon_ticks=horizon, config_bytes=cfg_t, intervention="flip",
        )
        assert zero_info["forbidden_bytes_changed"] == 0
        assert zero_info["diag_nonzero_slots_after"] == 0
        assert zero_info["w32_bytes_changed"] == 0
        assert zero_info["net_bytes_changed"] == 0
        assert zero_info["hist_bytes_changed"] == 0
        assert zero_info["sched_bytes_changed"] == 0
        assert flip_info["forbidden_bytes_changed"] == 0
        assert flip_info["diag_nonzero_slots_after"] == flip_info["diag_nonzero_slots_before"]
        total_nz_before += zero_info["diag_nonzero_slots_before"]

        # Tampering with a non-diagonal byte (e.g. energy byte) MUST fail verify_fork_isolation.
        s_intact, _ = cp.restore_checkpoint(
            intact_blob, source_digest=source, assignment_digest=asg_t,
            horizon_ticks=horizon, config_bytes=cfg_t,
        )
        s_zero, _ = cp.restore_checkpoint(
            zero_blob, source_digest=source, assignment_digest=asg_t,
            horizon_ticks=horizon, config_bytes=cfg_t,
        )
        s_flip, _ = cp.restore_checkpoint(
            flip_blob, source_digest=source, assignment_digest=asg_t,
            horizon_ticks=horizon, config_bytes=cfg_t,
        )
        assert rs.verify_fork_isolation(s_intact, s_zero, "zero")["forbidden_bytes_changed"] == 0
        assert rs.verify_fork_isolation(s_intact, s_flip, "flip")["forbidden_bytes_changed"] == 0
        bad = bytearray(s_zero)
        bad[cp.W32_ENERGY_OFFSET] ^= 1
        with pytest.raises(ValueError, match="non-diagonal bytes"):
            rs.verify_fork_isolation(s_intact, bytes(bad), "zero")

    assert total_nz_before > 0, "fixture should evolve nonzero diagonals before fork"

    # Continue all 4 matched arms under freeze_mutations=True and verify exact invariants.
    timing = dict(setup=0.0, upload=0.0, execution=0.0, download=0.0, verification=0.0)
    with sr._compiled_session(False) as (cpu_lib, _sha, _tmp):
        out_frozen = rs._run_fork_continuation_batch(
            cpu_lib, req_true, source=source, fork_ckpts=fork_ckpts,
            fork_tick=fork_tick, post_fork_ticks=post_fork, washout_ticks=12,
            freeze_mutations=True, timing=timing,
        )
        out_unfrozen = rs._run_fork_continuation_batch(
            cpu_lib, req_true, source=source, fork_ckpts=fork_ckpts,
            fork_tick=fork_tick, post_fork_ticks=post_fork, washout_ticks=12,
            freeze_mutations=False, timing=timing,
        )
    assert out_frozen["intact_equals_sham_all"] is True
    assert out_frozen["max_frozen_mutation_delta"] == 0
    assert out_frozen["max_ablated_diag_nonzero_end"] == 0
    assert out_frozen["max_ablated_post_washout_lag7"] == 0
    assert out_frozen["summary_intact_minus_ablated"]["digest_diverged_end_count"] >= 1
    assert out_frozen["summary_intact_minus_flipped"]["digest_diverged_end_count"] >= 1
    # With freeze_mutations=False, mutations resume normally.
    mut_total = sum(
        r["arms"]["intact"]["post_fork_native_mutations"] + r["arms"]["intact"]["post_fork_controller_mutations"]
        for r in out_unfrozen["per_origin_results"]
    )
    assert mut_total > 0

    # Verify default resume_from_checkpoint(..., freeze_mutations=False) matches explicit flag.
    r_def = sr.resume_from_checkpoint(req_true, res_t["checkpoint_blobs"])
    r_f = sr.resume_from_checkpoint(req_true, res_t["checkpoint_blobs"], freeze_mutations=False)
    r_t = sr.resume_from_checkpoint(req_true, res_t["checkpoint_blobs"], freeze_mutations=True)
    assert r_def["scientific_sha256"] == r_f["scientific_sha256"]
    assert "freeze_mutations" not in r_def
    assert r_t["freeze_mutations"] is True
    assert r_t["scientific_sha256"] != r_def["scientific_sha256"]


@pytest.mark.skipif(not CUDA_OK, reason="CUDA sm_75 not available")
def test_cpu_cuda_parity_panel_and_4arm_ablation():
    origins = [829_010_001, 829_011_010]
    res = rs.verify_panel_and_ablation_parity(
        origins=origins,
        parity_origins=2,
        pre_fork_ticks=96,
        post_fork_ticks=32,
        ecology=_TEST_ECO,
    )
    assert res["panel"]["self_connections_false"]["exact_parity"] is True
    assert res["panel"]["self_connections_true"]["exact_parity"] is True
    abl = res["ablation_frozen_4arm"]
    assert abl["exact_parity"] is True
    assert abl["intact_equals_sham_all"] is True
    assert abl["max_frozen_mutation_delta"] == 0
    assert sum(abl["fork_diag_nonzero_slots"]) > 0
    assert abl["ablated_diverged_end_count"] >= 1
    assert abl["flipped_diverged_end_count"] >= 1


def test_compact_1024_schema_and_double_run_scientific_sha256_invariance():
    with tempfile.TemporaryDirectory() as td:
        handoff_a = Path(td) / "handoff_a.json"
        handoff_b = Path(td) / "handoff_b.json"
        kwargs = dict(
            n_origins=4,
            origin_base=828_000_001,
            origin_stride=1009,
            horizon_ticks=128,
            sample_horizons=(0, 32, 64, 128),
            extended_n_origins=2,
            extended_horizon_ticks=192,
            extended_sample_horizons=(0, 64, 128, 192),
            post_fork_ticks=64,
            recovery_n_origins=2,
            batch_width=4,
            dispatch_ticks=32,
            backend="cpu",
            workers=2,
            n_boot=200,
            ecology=_TEST_ECO,
            verify_parity=False,
        )
        run1 = rs.run_1024_and_causality_study(**kwargs, handoff_out=handoff_a)
        run2 = rs.run_1024_and_causality_study(**kwargs, handoff_out=handoff_b)
        assert run1["scientific_sha256"] == run2["scientific_sha256"]
        assert run1["execution_metadata_sha256"] != run2["execution_metadata_sha256"]

        ho = json.loads(handoff_a.read_text(encoding="utf-8"))
        assert ho["schema_version"] == rs.SCHEMA_HANDOFF
        assert ho["experimental_status"] == "unqualified"
        assert ho["erg_commissioned"] is False
        assert ho["input_mode"] == "native_energy"
        assert ho["growth_mode"] == "silent_copy"
        assert ho["externally_supplied_computation"] is False
        assert ho["native_sensors_unchanged"] is True
        assert ho["max_rows"] == 6
        assert ho["extended_8192"]["consistent_with_main_at_overlap"] is True
        assert ho["causal_ablation"]["intact_equals_sham_all"] is True
        assert ho["causal_ablation"]["freeze_mutations"] is True
        assert ho["causal_ablation"]["max_frozen_mutation_delta"] == 0
        assert ho["causal_ablation"]["max_ablated_diag_nonzero_end"] == 0
        assert ho["causal_ablation"]["max_ablated_post_washout_lag7"] == 0

        descs = ho["sampled_descendants"]
        assert len(descs) > 0
        assert any(d["self_connections"] is False for d in descs)
        assert any(d["self_connections"] is True for d in descs)
        for d in descs:
            assert 0 <= d["rows"] <= 6
            assert set(d["ancestry"]) == {"uid", "parent_a_uid", "parent_b_uid", "generation_depth"}
            assert len(d["native_policy_weights"]) == 112
            assert len(d["diag"]) == d["rows"]
            assert d["strand_a_size"] <= 6 and d["strand_b_size"] <= 6
            assert "physiology" in d and "sample_stratum" in d and "extinct" in d
            if not d["self_connections"]:
                assert all(v == 0 for v in d["diag"])
