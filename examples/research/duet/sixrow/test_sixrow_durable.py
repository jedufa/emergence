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
    assert semantic_sha256(req) == semantic_sha256(req_alt)
    assert execution_sha256(req) != execution_sha256(req_alt)

    # Scientific changes must mutate semantic_sha256.
    assert semantic_sha256(req) != semantic_sha256(_base_req(horizon_ticks=65, chunk_ticks=65, sample_horizons=[0, 65]))
    assert semantic_sha256(req) != semantic_sha256(_base_req(rows=5))
    assert semantic_sha256(req) != semantic_sha256(_base_req(field_seed=300013))
    assert semantic_sha256(req) != semantic_sha256(_base_req(schedule_seed=400039))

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
    with sr._compiled_session(False) as (lib, _sha):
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
def test_cpu_cuda_exact_parity_and_bidirectional_exchange():
    req_cpu = _base_req(backend="cpu", workers=2, batch_width=4, dispatch_ticks=11)
    req_cuda = _base_req(backend="cuda", workers=1, batch_width=4, dispatch_ticks=11)

    res_cpu = run_sixrow_campaign(req_cpu)
    res_cuda = run_sixrow_campaign(req_cuda)
    for wa, wb in zip(res_cpu["worlds"], res_cuda["worlds"], strict=True):
        assert wa["digest"] == wb["digest"], f"CPU vs CUDA digest mismatch for {wa['origin']}/{wa['arm']}"
        assert wa["snapshots"] == wb["snapshots"], f"CPU vs CUDA snapshot mismatch for {wa['origin']}/{wa['arm']}"

    # Bidirectional cross-backend checkpoint exchange at mid-horizon tick 29.
    mid = 29
    leg1_cpu = run_sixrow_campaign(req_cpu, stop_at_tick=mid, return_checkpoints=True)
    leg1_cuda = run_sixrow_campaign(req_cuda, stop_at_tick=mid, return_checkpoints=True)

    cpu_to_cuda = resume_from_checkpoint(req_cuda, leg1_cpu["checkpoint_blobs"])
    cuda_to_cpu = resume_from_checkpoint(req_cpu, leg1_cuda["checkpoint_blobs"])

    for ref, c2g, g2c in zip(res_cpu["worlds"], cpu_to_cuda["worlds"], cuda_to_cpu["worlds"], strict=True):
        assert c2g["digest"] == ref["digest"], f"CPU->CUDA mismatch {ref['origin']}/{ref['arm']}"
        assert g2c["digest"] == ref["digest"], f"CUDA->CPU mismatch {ref['origin']}/{ref['arm']}"
        assert c2g["mutations_total"] == ref["mutations_total"]
        assert g2c["births"] == ref["births"] and g2c["deaths"] == ref["deaths"]


@pytest.mark.skipif(not CUDA_OK, reason="CUDA/nvcc not available")
def test_uncertainty_modes_and_uninformative_omitted_parity():
    for umode in ("temporal", "mixed"):
        for inf_mode in ("unrelated", "omitted"):
            kw = dict(
                origins=[820001],
                arms=["active", "uninformative", "masked", "baseline"],
                horizon_ticks=32,
                chunk_ticks=32,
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
            for a, b in zip(r_cpu["worlds"], r_cuda["worlds"], strict=True):
                assert a["digest"] == b["digest"], f"parity fail {umode}/{inf_mode}/{a['arm']}"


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
