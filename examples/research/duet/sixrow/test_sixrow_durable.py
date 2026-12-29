"""Comprehensive tests for opt-in <=6-row durable execution and descendant export."""
from __future__ import annotations

import ctypes as ct
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import pytest

from examples.research.duet.eimf import signed_schedule as sched
from examples.research.duet.sixrow import (
    ALL_ARMS,
    DIAGNOSTIC_ARMS,
    EVOLVING_ARMS,
    MAX_ROWS,
    SCHEMA_REQUEST,
    arm_metadata,
    assignment_sha256,
    contract as cp,
    execution_sha256,
    export_descendants,
    make_request,
    resume_from_checkpoint,
    restore_checkpoint,
    run_sixrow_campaign,
    seal_checkpoint,
    semantic_sha256,
    source_sha256,
    validate_request,
)
from examples.research.duet.sixrow import runner as sr

PY = sys.executable
REPO = Path(__file__).resolve().parents[4]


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


def _base_req(**kwargs) -> dict:
    defaults = dict(
        origins=[910001, 910002],
        horizon_ticks=64,
        arms=list(ALL_ARMS),
        rows=6,
        init_rows=2,
        field_seed=300011,
        schedule_seed=400037,
        schedule=dict(
            mode="unseen_irregular",
            switch_prob=0.10,
            blank_prob=0.12,
            dwell_range=[8, 16],
            initial_polarity=None,
        ),
        ecology=dict(
            p_bad=0.25,
            uptake_base=6,
            carrying_base=64,
            carrying_variation=15,
            growth_base=3,
            growth_variation=2,
            controller_cost=4,
            mutation_prob_per_1024=32,
            resize_prob_per_1024=48,
        ),
        chunk_ticks=64,
        dispatch_ticks=16,
        batch_width=4,
        backend="cpu",
        workers=2,
        sample_horizons=[0, kwargs.get("horizon_ticks", 64)],
        sample_size=8,
    )
    defaults.update(kwargs)
    return make_request(**defaults)


def test_request_schema_and_arm_segregation():
    req = _base_req()
    assert req["schema_version"] == SCHEMA_REQUEST
    assert req["experimental_status"] == "unqualified"
    assert req["erg_commissioned"] is False
    assert 1 <= req["rows"] <= MAX_ROWS

    for arm in EVOLVING_ARMS:
        m = arm_metadata(arm)
        assert m["diagnostic_only"] is False and m["inside_evolving_population"] is True
    for arm in DIAGNOSTIC_ARMS:
        m = arm_metadata(arm)
        assert m["diagnostic_only"] is True and m["inside_evolving_population"] is False

    # Execution choices must not mutate semantic_sha256.
    req_alt = _base_req(
        chunk_ticks=13,
        resume_cursor=7,
        dispatch_ticks=5,
        batch_width=1,
        backend="cuda",
        workers=1,
        sample_horizons=[0, 64],
        sample_size=2,
    )
    assert req["self_connections"] is False
    assert req["input_mode"] == "native_energy"
    assert req["growth_mode"] == "blank"
    assert cp.input_mode_metadata("native_energy")["externally_supplied_computation"] is False
    assert cp.input_mode_metadata("native_energy")["native_sensors_unchanged"] is True
    assert cp.input_mode_metadata("external_signed_evidence")["externally_supplied_computation"] is True
    assert cp.input_mode_metadata("external_signed_evidence")["native_sensors_unchanged"] is False
    assert semantic_sha256(req) == semantic_sha256(req_alt)
    assert execution_sha256(req) != execution_sha256(req_alt)

    # Scientific changes must mutate semantic_sha256.
    assert semantic_sha256(req) != semantic_sha256(_base_req(horizon_ticks=65, chunk_ticks=65, sample_horizons=[0, 65]))
    assert semantic_sha256(req) != semantic_sha256(_base_req(rows=5))
    assert semantic_sha256(req) != semantic_sha256(_base_req(field_seed=300013))
    assert semantic_sha256(req) != semantic_sha256(_base_req(schedule_seed=400039))
    assert semantic_sha256(req) != semantic_sha256(_base_req(self_connections=True))
    assert semantic_sha256(req) != semantic_sha256(_base_req(input_mode="external_signed_evidence"))
    assert semantic_sha256(req) != semantic_sha256(_base_req(growth_mode="silent_copy"))

    # Fail-closed validation rejections.
    bad_cases = [
        dict(rows=0),
        dict(rows=7),
        dict(init_rows=7),
        dict(rows=3, init_rows=4),
        dict(arms=["active", "active"]),
        dict(arms=["unknown"]),
        dict(origins=[1, 1]),
        dict(chunk_ticks=65),
        dict(resume_cursor=65),
        dict(sample_horizons=[32, 16]),
        dict(self_connections=1),
        dict(input_mode="bad_mode"),
        dict(growth_mode="bad_growth"),
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            _base_req(**bad)

    raw_bad = _base_req()
    raw_bad["experimental_status"] = "qualified"
    with pytest.raises(ValueError):
        validate_request(raw_bad)

    raw_erg = _base_req()
    raw_erg["erg_commissioned"] = True
    with pytest.raises(ValueError):
        validate_request(raw_erg)


def test_v2_schedule_leakage_audit_all_modes():
    modes = ["irregular", "blanks_no_reversal", "reversals_no_blank", "steady", "unseen_irregular"]
    n_seeds = 48
    n_ticks = 160
    with sr._compiled_session(False) as (lib, _sha, _tmp):
        pol = (ct.c_int32 * n_ticks)()
        blank = (ct.c_uint8 * n_ticks)()
        switched = (ct.c_uint8 * n_ticks)()
        cue = (ct.c_int32 * n_ticks)()
        for mode in modes:
            schedules = []
            for s_idx in range(n_seeds):
                req = _base_req(
                    horizon_ticks=n_ticks,
                    chunk_ticks=n_ticks,
                    sample_horizons=[0, n_ticks],
                    field_seed=510001 + s_idx * 17,
                    schedule_seed=710003 + s_idx * 31,
                    schedule=dict(
                        mode=mode,
                        switch_prob=0.04,
                        blank_prob=0.08,
                        dwell_range=[8, 32],
                        initial_polarity=None,
                    ),
                )
                cfg = cp.pack_config(req, req["origins"][0], "active")
                assert lib.preview_schedule(cfg, n_ticks, pol, blank, switched, cue) == 0
                steps = [
                    dict(
                        tick=t,
                        polarity=int(pol[t]),
                        blank=bool(blank[t]),
                        switched=bool(switched[t]),
                        cue_sign=int(cue[t]),
                    )
                    for t in range(n_ticks)
                ]
                schedules.append({"steps": steps})
                if mode in ("blanks_no_reversal", "steady"):
                    assert not any(st["switched"] for st in steps)
                if mode in ("reversals_no_blank", "steady"):
                    assert not any(st["blank"] for st in steps)
            audit = sched.audit_leakage(schedules)
            assert audit["passed"], f"mode={mode} leaked: {audit['leaked_pairs']}"
            if mode in ("irregular", "reversals_no_blank", "unseen_irregular"):
                flat = [st for sc in schedules for st in sc["steps"]]
                tob = sched.toggle_on_blank_accuracy(flat)
                assert not tob["shortcut_detected"], f"mode={mode} toggle-on-blank leak: {tob}"


def _run_subprocess_script(code: str, payload: dict) -> dict:
    proc = subprocess.run(
        [PY, "-c", code],
        cwd=REPO,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_cross_process_uninterrupted_vs_chunked_resume_exact():
    req_full = _base_req(horizon_ticks=64, chunk_ticks=64, sample_horizons=[0, 16, 32, 64])
    uninterrupted = run_sixrow_campaign(req_full)

    with tempfile.TemporaryDirectory(prefix="eiel_sixrow_ckpt_", dir="/tmp") as tmp:
        ckpt_dir = Path(tmp)
        script = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "from examples.research.duet.sixrow import run_sixrow_campaign, resume_from_checkpoint\n"
            "p = json.loads(sys.stdin.read())\n"
            "cdir = Path(p['ckpt_dir'])\n"
            "if p['start'] == 0:\n"
            "    res = run_sixrow_campaign(p['req'], checkpoint_dir=cdir, stop_at_tick=p['stop'])\n"
            "else:\n"
            "    ckpts = {}\n"
            "    for o in p['req']['origins']:\n"
            "        for a in p['req']['arms']:\n"
            "            ckpts[(o, a)] = (cdir / f'o{o}_{a}_t{p[\"start\"]}.ckpt').read_bytes()\n"
            "    res = resume_from_checkpoint(p['req'], ckpts, checkpoint_dir=cdir, stop_at_tick=p['stop'])\n"
            "print(json.dumps(res))\n"
        )
        req_chunk = _base_req(horizon_ticks=64, chunk_ticks=17, sample_horizons=[0, 16, 32, 64])
        leg1 = _run_subprocess_script(script, {"req": req_chunk, "ckpt_dir": str(ckpt_dir), "start": 0, "stop": 17})
        leg2 = _run_subprocess_script(script, {"req": req_chunk, "ckpt_dir": str(ckpt_dir), "start": 17, "stop": 40})
        resumed = _run_subprocess_script(script, {"req": req_chunk, "ckpt_dir": str(ckpt_dir), "start": 40, "stop": 64})

    assert len(uninterrupted["worlds"]) == len(resumed["worlds"])
    for idx, (wa, wb) in enumerate(zip(uninterrupted["worlds"], resumed["worlds"], strict=True)):
        for key in (
            "origin", "arm", "physical_ticks", "alive", "births", "deaths",
            "living_descendants", "max_gen_depth", "mutations_total",
            "controller_mutations", "decisions", "gathers", "paid",
            "intake_sum", "digest",
        ):
            assert wa[key] == wb[key], f"{wa['origin']}/{wa['arm']} mismatch on {key}"
        merged_snaps: dict[int, dict] = {}
        for leg in (leg1, leg2, resumed):
            for snap in leg["worlds"][idx]["snapshots"]:
                merged_snaps[snap["tick"]] = snap
        ordered_snaps = [merged_snaps[t] for t in sorted(merged_snaps)]
        assert wa["snapshots"] == ordered_snaps, f"{wa['origin']}/{wa['arm']} snapshot mismatch"


@pytest.mark.skipif(not CUDA_OK, reason="CUDA/nvcc not available")
@pytest.mark.parametrize(
    "self_conn,growth_mode",
    [(False, "blank"), (False, "silent_copy"), (True, "blank"), (True, "silent_copy")],
)
def test_native_energy_self_connections_parity_exchange_and_isolation(self_conn, growth_mode):
    """Exact CPU==CUDA parity & bidirectional exchange under isolated native_energy mode."""
    kw = dict(
        origins=[910001, 910002],
        horizon_ticks=96,
        arms=list(ALL_ARMS),
        rows=6,
        init_rows=2,
        self_connections=self_conn,
        input_mode="native_energy",
        growth_mode=growth_mode,
        ecology=dict(
            p_bad=0.10,
            uptake_base=8,
            carrying_base=96,
            carrying_variation=15,
            growth_base=4,
            growth_variation=2,
            controller_cost=1,
            mutation_prob_per_1024=64,
            resize_prob_per_1024=96,
        ),
        chunk_ticks=96,
        dispatch_ticks=11,
        batch_width=4,
        sample_horizons=[1, 96],
        sample_size=16,
    )
    req_cpu = _base_req(backend="cpu", workers=2, **kw)
    req_cuda = _base_req(backend="cuda", workers=1, **kw)

    res_cpu = run_sixrow_campaign(req_cpu)
    res_cuda = run_sixrow_campaign(req_cuda)
    assert res_cpu["externally_supplied_computation"] is False
    assert res_cpu["native_sensors_unchanged"] is True
    assert res_cpu["scientific_sha256"] == res_cuda["scientific_sha256"]
    assert res_cpu["execution_metadata_sha256"] != res_cuda["execution_metadata_sha256"]

    for wa, wb in zip(res_cpu["worlds"], res_cuda["worlds"], strict=True):
        assert wa["digest"] == wb["digest"], f"CPU vs CUDA mismatch {wa['origin']}/{wa['arm']}"
        assert wa["snapshots"] == wb["snapshots"], f"snapshot mismatch {wa['origin']}/{wa['arm']}"
        # At tick 1 (decision at tick 0), native scent is 0 so features[8] MUST be -16 regardless of cue.
        t1_snap = wa["snapshots"][0]
        assert t1_snap["tick"] == 1 and t1_snap["samples"]
        for agent in t1_snap["samples"]:
            fl = agent["features_and_logits"]
            assert fl is not None
            assert fl["features"][8] == -16
        if wa["arm"] in ("active", "uninformative", "masked", "inactive"):
            assert wa["lag7_probes"] > 0
            if not self_conn:
                assert wa["diag_nonzero_agents"] == 0
                assert wa["diag_copies"] == 0
                assert wa["lag7_hidden_delta"] == 0
                assert wa["lag7_score_delta"] == 0
                assert wa["lag7_action_delta"] == 0
            else:
                assert wa["diag_nonzero_agents"] > 0
                assert wa["lag7_hidden_delta"] > 0

    if growth_mode == "silent_copy":
        assert any(w["growth_eligible"] > 0 for w in res_cpu["worlds"])
        if self_conn:
            assert any(w["diag_copies"] > 0 for w in res_cpu["worlds"])
        else:
            assert all(w["diag_copies"] == 0 for w in res_cpu["worlds"])

    # Bidirectional cross-backend checkpoint exchange at mid-horizon tick 29.
    mid = 29
    leg1_cpu = run_sixrow_campaign(req_cpu, stop_at_tick=mid, return_checkpoints=True)
    leg1_cuda = run_sixrow_campaign(req_cuda, stop_at_tick=mid, return_checkpoints=True)
    cpu_to_cuda = resume_from_checkpoint(req_cuda, leg1_cpu["checkpoint_blobs"])
    cuda_to_cpu = resume_from_checkpoint(req_cpu, leg1_cuda["checkpoint_blobs"])
    assert cpu_to_cuda["scientific_sha256"] == cuda_to_cpu["scientific_sha256"]
    for ref, l1, c2g, g2c in zip(
        res_cpu["worlds"], leg1_cpu["worlds"], cpu_to_cuda["worlds"], cuda_to_cpu["worlds"], strict=True
    ):
        assert c2g["digest"] == ref["digest"]
        assert g2c["digest"] == ref["digest"]
        assert c2g["lag7_hidden_delta"] == ref["lag7_hidden_delta"]
        assert g2c["lag7_action_delta"] == ref["lag7_action_delta"]
        assert l1["snapshots"] + c2g["snapshots"] == ref["snapshots"]
        assert l1["snapshots"] + g2c["snapshots"] == ref["snapshots"]


@pytest.mark.skipif(not CUDA_OK, reason="CUDA/nvcc not available")
def test_uncertainty_modes_and_uninformative_omitted_parity():
    for umode in ("temporal", "mixed"):
        for inf_mode in ("unrelated", "omitted"):
            kw = dict(
                origins=[820001],
                arms=["active", "uninformative", "masked", "baseline"],
                horizon_ticks=32,
                chunk_ticks=32,
                input_mode="external_signed_evidence",
                sample_horizons=[1, 32],
                ecology=dict(
                    p_bad=0.60,
                    cue_reliability=0.80,
                    uncertainty_mode=umode,
                    block_ticks=4,
                    uptake_base=6,
                    carrying_base=48,
                    carrying_variation=15,
                    growth_base=2,
                    growth_variation=2,
                    controller_cost=2,
                    uninformative_mode=inf_mode,
                ),
            )
            r_cpu = run_sixrow_campaign(_base_req(backend="cpu", workers=1, **kw))
            r_cuda = run_sixrow_campaign(_base_req(backend="cuda", workers=1, **kw))
            assert r_cpu["externally_supplied_computation"] is True
            assert r_cpu["native_sensors_unchanged"] is False
            assert r_cpu["scientific_sha256"] == r_cuda["scientific_sha256"]
            for a, b in zip(r_cpu["worlds"], r_cuda["worlds"], strict=True):
                assert a["digest"] == b["digest"], f"parity fail {umode}/{inf_mode}/{a['arm']}"
            # Verify legacy external_signed_evidence still overrides features[8] = 16 * cue.
            for agent in r_cpu["worlds"][0]["snapshots"][0]["samples"]:
                fl = agent["features_and_logits"]
                assert fl["features"][8] == 16 * fl["cue"]


def test_positive_controls_representability_and_native_execution():
    diff_ctrl = cp.native_energy_diff_2row_control()
    loop_ctrl = cp.native_energy_selfloop_1row_control()

    # Valid pairings pass.
    rep_diff = cp.validate_positive_control(diff_ctrl, self_connections=False, input_mode="native_energy")
    assert rep_diff["representable"] is True and rep_diff["has_self_connections"] is False
    rep_loop = cp.validate_positive_control(loop_ctrl, self_connections=True, input_mode="native_energy")
    assert rep_loop["representable"] is True and rep_loop["has_self_connections"] is True

    # Invalid pairings fail closed.
    with pytest.raises(ValueError, match="self-connections"):
        cp.validate_positive_control(loop_ctrl, self_connections=False, input_mode="native_energy")
    with pytest.raises(ValueError, match="input_mode"):
        cp.validate_positive_control(diff_ctrl, self_connections=False, input_mode="external_signed_evidence")
    for bad_patch in (
        {"rows": 7},
        {"externally_supplied_computation": True},
        {"native_sensors_unchanged": False},
        {"uses_external_cue_product": True},
        {"uses_external_tables": True},
        {"uses_native_controller_action": False},
        {"self_connections_required": False},
    ):
        forged = dict(loop_ctrl)
        forged.update(bad_patch)
        with pytest.raises(ValueError):
            cp.validate_positive_control(forged, self_connections=True, input_mode="native_energy")

    # 1. Native 2-row energy-difference comparator (j < i, native_energy, zero lag-7 sensitivity).
    rising = sr.evaluate_native_positive_control(
        diff_ctrl,
        self_connections=False,
        input_mode="native_energy",
        readings=diff_ctrl["rising_readings"],
        prefix_h=diff_ctrl["prefix_h"],
        native_scores=[0] * 7,
    )
    falling = sr.evaluate_native_positive_control(
        diff_ctrl,
        self_connections=False,
        input_mode="native_energy",
        readings=diff_ctrl["falling_readings"],
        prefix_h=diff_ctrl["prefix_h"],
        native_scores=[0] * 7,
    )
    assert rising["diag"] == [0, 0] and rising["factual_h"] == [25, 3]
    assert rising["factual_action"] == 5 and falling["factual_h"] == [22, -3]
    assert falling["factual_action"] == 0
    diff_lag7 = sr.evaluate_native_positive_control(
        diff_ctrl,
        self_connections=False,
        input_mode="native_energy",
        readings=diff_ctrl["lag7_readings"],
        prefix_h=diff_ctrl["lag7_prefix_h"],
        replace_lag=7,
        replacement=diff_ctrl["lag7_readings"][1],
        origin=2936007318,
    )
    assert diff_lag7["used_native_controller_action"] is True
    assert diff_lag7["native_features"][8] == -16  # native scent=0 -> -16, untouched
    assert diff_lag7["hidden_delta"] is False
    assert diff_lag7["factual_scores"] == diff_lag7["altered_scores"]
    assert diff_lag7["factual_action"] == diff_lag7["altered_action"]

    # 2. Native 1-row diagonal-loop lag-7 witness (exact duplication/recurrence witnesses.csv row 1).
    wit = sr.evaluate_native_positive_control(
        loop_ctrl,
        self_connections=True,
        input_mode="native_energy",
        readings=loop_ctrl["lag7_readings"],
        prefix_h=loop_ctrl["prefix_h"],
        replace_lag=7,
        replacement=loop_ctrl["lag7_readings"][1],
        native_scores=loop_ctrl["captured_native_scores"],
    )
    assert wit["diag"] == [-1]
    assert wit["factual_h"] == [-2] and wit["altered_h"] == [4]
    assert wit["hidden_delta"] is True
    assert wit["factual_adjustments"] == [-96, 0, 96, 0, 0, 0, 0]
    assert wit["altered_adjustments"] == [96, 0, -96, 0, 0, 0, 0]
    assert wit["factual_scores"] == [-45, 40, 117, -48, 24, 123, -202]
    assert wit["altered_scores"] == [147, 40, -75, -48, 24, 123, -202]
    assert wit["factual_action"] == 5 and wit["altered_action"] == 0

    # Also execute on real W32 make_row + controller_action (native_scores=None).
    wit_native = sr.evaluate_native_positive_control(
        loop_ctrl,
        self_connections=True,
        input_mode="native_energy",
        readings=loop_ctrl["lag7_readings"],
        prefix_h=loop_ctrl["prefix_h"],
        replace_lag=7,
        replacement=loop_ctrl["lag7_readings"][1],
        origin=2936007318,
    )
    assert wit_native["used_native_controller_action"] is True
    assert wit_native["native_features"][8] == -16
    assert wit_native["hidden_delta"] is True and wit_native["factual_h"] == [-2] and wit_native["altered_h"] == [4]

    # Verify raw C++ kernel gives strictly ZERO lag-7 delta on the exact same strands when self_connections=0.
    with sr._compiled_session(False) as (lib, _sha, _tmp):
        sa = (ct.c_int8 * len(loop_ctrl["strand_a"]))(*loop_ctrl["strand_a"])
        sb = (ct.c_int8 * len(loop_ctrl["strand_b"]))(*loop_ctrl["strand_b"])
        pref = (ct.c_int * cp.MAX_ROWS)(23, 0, 0, 0, 0, 0)
        reads = (ct.c_int * 7)(*loop_ctrl["lag7_readings"])
        ns = (ct.c_int * 7)(*loop_ctrl["captured_native_scores"])
        diag_out, fh, ah = (ct.c_int * 6)(), (ct.c_int * 6)(), (ct.c_int * 6)()
        fa, aa, fs, alts = (ct.c_int * 7)(), (ct.c_int * 7)(), (ct.c_int * 7)(), (ct.c_int * 7)()
        acts, feats = (ct.c_int * 2)(), (ct.c_int8 * 16)()
        rc = lib.eval_native_control(
            sa, 1, sb, 1, 0, pref, reads, 7, 7, loop_ctrl["lag7_readings"][1], ns, 1,
            diag_out, fh, ah, fa, aa, fs, alts, acts, feats,
        )
        assert rc == 0
        assert diag_out[0] == 0
        assert fh[0] == 23 and ah[0] == 23
        assert list(fs) == list(alts) and acts[0] == acts[1]


def test_scientific_sha256_deterministic_and_separate_from_execution_metadata():
    req = _base_req(origins=[910001], arms=["active", "masked"], horizon_ticks=24, chunk_ticks=24, sample_horizons=[0, 24])
    r1 = run_sixrow_campaign(req)
    r2 = run_sixrow_campaign(req)
    assert r1["scientific_sha256"] == r2["scientific_sha256"]
    assert r1["execution_metadata"]["temp_build_dir"] != r2["execution_metadata"]["temp_build_dir"]
    assert r1["execution_metadata"]["seconds"] != r2["execution_metadata"]["seconds"]
    assert r1["execution_metadata_sha256"] != r2["execution_metadata_sha256"]
    for forbidden in ("seconds", "build_sha256", "temp_build_dir", "execution_metadata"):
        assert forbidden not in json.dumps(r1["worlds"])
    # Toggling self_connections must change scientific_sha256.
    req_sc = _base_req(
        origins=[910001], arms=["active", "masked"], horizon_ticks=24, chunk_ticks=24,
        sample_horizons=[0, 24], self_connections=True,
    )
    r_sc = run_sixrow_campaign(req_sc)
    assert r_sc["scientific_sha256"] != r1["scientific_sha256"]


def test_batch_width_and_dispatch_invariance():
    origins = [700001, 700002, 700003, 700004, 700005]
    arms = ["active", "masked"]
    ref = run_sixrow_campaign(_base_req(origins=origins, arms=arms, horizon_ticks=40, chunk_ticks=40, batch_width=1, dispatch_ticks=1))
    ref_digests = {(w["origin"], w["arm"]): w["digest"] for w in ref["worlds"]}
    for bw in (4, 8):
        cur = run_sixrow_campaign(_base_req(origins=origins, arms=arms, horizon_ticks=40, chunk_ticks=40, batch_width=bw, dispatch_ticks=7))
        cur_digests = {(w["origin"], w["arm"]): w["digest"] for w in cur["worlds"]}
        assert cur_digests == ref_digests
    if CUDA_OK:
        for bw, dt in ((1, 1), (4, 7), (8, 32)):
            cur = run_sixrow_campaign(_base_req(origins=origins, arms=arms, horizon_ticks=40, chunk_ticks=40, backend="cuda", workers=1, batch_width=bw, dispatch_ticks=dt))
            cur_digests = {(w["origin"], w["arm"]): w["digest"] for w in cur["worlds"]}
            assert cur_digests == ref_digests


def test_extinction_handling_and_resume():
    req = _base_req(
        origins=[600001],
        arms=["active", "baseline"],
        horizon_ticks=600,
        chunk_ticks=150,
        ecology=dict(
            p_bad=1.0,
            uptake_base=16,
            movement_cost=12,
            carrying_base=8,
            carrying_variation=0,
            growth_base=0,
            growth_variation=0,
            wdl_damage=16,
            jungle_damage_threshold=0,
            controller_cost=128,
        ),
        sample_horizons=[0, 600],
    )
    res_cpu = run_sixrow_campaign(req, return_checkpoints=True)
    for w in res_cpu["worlds"]:
        assert w["extinct"] is True and w["alive"] == 0
        assert 0 < w["physical_ticks"] < 600
        end_snap = w["snapshots"][-1]
        assert end_snap["extinct"] is True and end_snap["samples"] == []
    # Resuming an extinct checkpoint must stay extinct at exact stopped tick.
    resumed = resume_from_checkpoint(req, res_cpu["checkpoint_blobs"])
    for a, b in zip(res_cpu["worlds"], resumed["worlds"], strict=True):
        assert a["digest"] == b["digest"] and a["physical_ticks"] == b["physical_ticks"]
    if CUDA_OK:
        req_cuda = _base_req(
            origins=[600001],
            arms=["active", "baseline"],
            horizon_ticks=600,
            chunk_ticks=150,
            backend="cuda",
            workers=1,
            ecology=req["ecology"],
            sample_horizons=[0, 600],
        )
        res_cuda = run_sixrow_campaign(req_cuda)
        for a, b in zip(res_cpu["worlds"], res_cuda["worlds"], strict=True):
            assert a["digest"] == b["digest"] and a["physical_ticks"] == b["physical_ticks"]


def test_births_slot_reuse_mutations_and_descendant_export_logits():
    req = _base_req(
        origins=[555001],
        arms=["active", "adaptive"],
        rows=5,
        init_rows=2,
        horizon_ticks=160,
        chunk_ticks=160,
        input_mode="external_signed_evidence",
        ecology=dict(
            p_bad=0.0,
            uptake_base=8,
            carrying_base=96,
            carrying_variation=15,
            growth_base=4,
            growth_variation=2,
            controller_cost=1,
            mutation_prob_per_1024=64,
            resize_prob_per_1024=64,
        ),
        sample_horizons=[0, 80, 160],
        sample_size=12,
    )
    res = run_sixrow_campaign(req)
    active_w = res["worlds"][0]
    assert active_w["births"] > 0
    assert active_w["living_descendants"] > 0
    assert active_w["max_gen_depth"] >= 1
    assert active_w["controller_mutations"] > 0
    assert active_w["mutations_total"] >= active_w["controller_mutations"]

    end_snap = active_w["snapshots"][-1]
    assert end_snap["sample_count"] == 12
    uids = [s["uid"] for s in end_snap["samples"]]
    assert len(set(uids)) == 12
    assert any(u != 1 for u in uids)
    assert any(s["generation_depth"] > 0 and s["parent_a_uid"] > 0 and s["parent_b_uid"] > 0 for s in end_snap["samples"])
    for s in end_snap["samples"]:
        sw = s["sixrow_weights"]
        assert sw["rows"] <= 5 <= MAX_ROWS
        assert sw["zero_external_tables"] is True and sw["zero_hidden_layers"] is True
        assert "diagnostic_ref_pol" not in s
        assert len(s["native_policy_weights"]) == 112
        assert len(s["private_state"]) == sw["rows"]
        fl = s["features_and_logits"]
        assert fl is not None
        assert len(fl["features"]) == 16 and len(fl["logits"]) == 7 and len(fl["sixrow_offsets"]) == 7
        # Exact arithmetic check: native dot product + sixrow_offsets == logits.
        pol = s["native_policy_weights"]
        feats = fl["features"]
        for a in range(7):
            dot = sum(pol[a * 16 + f] * feats[f] for f in range(16)) + fl["sixrow_offsets"][a]
            assert dot == fl["logits"][a]
    # Diagnostic reference flag preserved on adaptive snapshot.
    adapt_w = res["worlds"][1]
    assert adapt_w["diagnostic_only"] is True and adapt_w["inside_evolving_population"] is False
    assert all("diagnostic_ref_pol" in s for s in adapt_w["snapshots"][-1]["samples"])
    # Row-width histogram respects max_rows=5.
    for width_str in end_snap["population_stats"]["row_width_histogram"]:
        assert int(width_str) <= 5


def test_corrupt_and_incompatible_checkpoint_rejection():
    req = _base_req(origins=[444001], arms=["active"], horizon_ticks=16, chunk_ticks=16, sample_horizons=[0, 16])
    res = run_sixrow_campaign(req, return_checkpoints=True)
    blob = res["checkpoint_blobs"][(444001, "active")]
    src = source_sha256()
    asg = assignment_sha256(req, 444001, "active")
    cfg = cp.pack_config(req, 444001, "active")

    # Sanity check: valid checkpoint restores cleanly.
    state, cur = restore_checkpoint(blob, source_digest=src, assignment_digest=asg, horizon_ticks=16, config_bytes=cfg, expected_next_tick=16)
    assert cur == 16 and len(state) == cp.CANONICAL_BYTES

    def expect_reject(bad_blob: bytes, **kw) -> None:
        args = dict(source_digest=src, assignment_digest=asg, horizon_ticks=16, config_bytes=cfg)
        args.update(kw)
        with pytest.raises(ValueError):
            restore_checkpoint(bad_blob, **args)

    # Truncated and oversized
    expect_reject(blob[:-1])
    expect_reject(blob + b"\x00")
    # Wrong magic
    expect_reject(b"DUET_D2_W32_V1\0" + blob[15:])
    # Bit flips in header, payload, and checksum
    for pos in (len(cp.CKPT_MAGIC), cp.CKPT_PREFIX_BYTES + 10, len(blob) - 1):
        mut = bytearray(blob)
        mut[pos] ^= 1
        expect_reject(bytes(mut))
    # Wrong schema version (re-signed so checksum passes, version check catches it)
    mut = bytearray(blob)
    struct.pack_into("<I", mut, len(cp.CKPT_MAGIC), 2)
    mut[-32:] = __import__("hashlib").sha256(mut[:-32]).digest()
    expect_reject(bytes(mut))
    # Wrong source_digest, assignment_digest, horizon_ticks, next_tick
    expect_reject(blob, source_digest="0" * 64)
    expect_reject(blob, assignment_digest="f" * 64)
    expect_reject(blob, horizon_ticks=32)
    expect_reject(blob, expected_next_tick=15)
    # Different origin or arm config mismatch
    expect_reject(blob, assignment_digest=assignment_sha256(req, 444002, "active"), config_bytes=cp.pack_config(req, 444002, "active"))
    expect_reject(blob, assignment_digest=assignment_sha256(_base_req(origins=[444001], arms=["masked"], horizon_ticks=16, chunk_ticks=16), 444001, "masked"),
                  config_bytes=cp.pack_config(_base_req(origins=[444001], arms=["masked"], horizon_ticks=16, chunk_ticks=16), 444001, "masked"))

    # Forged nonzero ref_pol inside evolving arm payload must be rejected by seal_checkpoint & restore.
    forged = bytearray(state)
    forged[cp.OVERLAY_LAYOUT["ref_pol"][0]] = 1
    with pytest.raises(ValueError):
        seal_checkpoint(bytes(forged), source_digest=src, assignment_digest=asg, horizon_ticks=16, next_tick=16, config_bytes=cfg)
    # Forged max_rows=7 inside payload must be rejected by verify_state_invariants.
    forged_rows = bytearray(state)
    cfg_off = cp.OVERLAY_LAYOUT["config"][0]
    struct.pack_into("<I", forged_rows, cfg_off + 4 * 4, 7)
    with pytest.raises(ValueError):
        cp.verify_state_invariants(bytes(forged_rows))
    # Forged header topology/input flags (re-signed so checksum passes) must be rejected.
    mut_flags = bytearray(blob)
    flags_off = len(cp.CKPT_MAGIC) + struct.calcsize("<IQQ32s32s32sII")
    struct.pack_into("<I", mut_flags, flags_off, cp.CKPT_FLAG_SELF_CONNECTIONS)
    mut_flags[-32:] = __import__("hashlib").sha256(mut_flags[:-32]).digest()
    expect_reject(bytes(mut_flags))
    # Cross self_connections / input_mode / growth_mode rejection.
    for alt_kw in (
        dict(self_connections=True),
        dict(input_mode="external_signed_evidence"),
        dict(growth_mode="silent_copy"),
    ):
        alt_req = _base_req(origins=[444001], arms=["active"], horizon_ticks=16, chunk_ticks=16, **alt_kw)
        expect_reject(blob, assignment_digest=assignment_sha256(alt_req, 444001, "active"),
                      config_bytes=cp.pack_config(alt_req, 444001, "active"))
    # Forged nonzero diag or lag7_hidden_delta under self_connections=False must be rejected.
    forged_diag = bytearray(state)
    forged_diag[cp.OVERLAY_LAYOUT["diag"][0]] = 1
    with pytest.raises(ValueError, match="nonzero diag"):
        cp.verify_state_invariants(bytes(forged_diag))
    forged_lag7 = bytearray(state)
    struct.pack_into("<I", forged_lag7, cp.OVERLAY_LAYOUT["lag7_hidden_delta"][0], 1)
    with pytest.raises(ValueError, match="lag7_hidden_delta"):
        cp.verify_state_invariants(bytes(forged_lag7))
