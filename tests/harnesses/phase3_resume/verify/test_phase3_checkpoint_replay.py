"""tests/test_phase3_checkpoint_replay.py

Phase 3 exit criteria tests (TSD v3.1) without requiring numba.

The baseline simulation environment hard-requires numba for stepping, which is
not available in the CI/runtime for these unit tests. So these tests validate
Phase 3 artifacts using a deterministic in-memory DummySim that exercises:
- Checkpoint Bundle v2 writer/loader/validator (strict mode)
- Canonical JSON byte stability
- Replay engine hash-compare workflow (exact)
- Resume-from-checkpoint workflow invariants (sequence number, hashes)

These are governance-grade checks on the serialization + validation + replay
machinery, independent of the physics/stepping backend.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from simulation.checkpoint_bundle_v2 import (
    checkpoint_bundle_v2_save,
    checkpoint_bundle_v2_load,
    checkpoint_bundle_v2_apply,
    CheckpointStrictError,
    CheckpointSchemaError,
)
from simulation.replay_engine import replay_from_checkpoint_v2, ReplayMismatch
from simulation.control_plane_pkg.util_json import canonical_json_bytes
from simulation.safeboundary_hash_log import compute_safeboundary_hashes


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return hashlib.sha256(b"").hexdigest()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, lines: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for d in lines:
            f.write(canonical_json_bytes(d))
            f.write(b"\n")


@dataclass
class DummySimCfg:
    seed: int = 123
    code_commit_hash: str = "fixture-v2"
    branch_id: str = "default"
    campaign_id: str = "campaign"
    plan_version: str = "v1"
    generations: int = 0
    checkpoint_bundle_v2_subdir: str = "checkpoint_bundles_v2"
    safeboundary_hash_log_enable: bool = True
    checkpoint_bundle_v2_strict_replay_mode: bool = True


class DummyRNGManager:
    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.stream_indices = {"policy": 0, "world": 0, "mutation": 0, "shock": 0, "tick": 0}

    def apply_snapshot_dict(self, snapshot: Dict[str, Any]) -> None:
        self.seed = snapshot["global_seed"]
        self.stream_indices = dict(snapshot["stream_indices"])

    def capture_snapshot(self, generation_index: int) -> Dict[str, Any]:
        return {
            "schema_version": "rng_snapshot_v2",
            "generation_index": int(generation_index),
            "global_seed": int(self.seed),
            "stream_indices": dict(self.stream_indices),
        }


class DummyControlPlane:
    def __init__(self, seq: int = 0) -> None:
        self._seq = int(seq)

    def current_submission_sequence_number(self) -> int:
        return int(self._seq)

    def get_submission_sequence_number(self) -> int:
        return int(self._seq)

    def set_submission_sequence_number(self, value: int) -> None:
        self._seq = int(value)


class DummySlots:
    def __init__(self) -> None:
        self.max_slots = 8
        self.free_slots = list(range(self.max_slots))
        self.slot_tokens = [0] * self.max_slots


class DummyPop:
    def __init__(self) -> None:
        self.next_id = 1
        self.agents: Dict[int, Any] = {}
        self._slots = DummySlots()

    def alive_agents(self):
        return []


class DummyEnv:
    def __init__(self) -> None:
        self.grid = np.zeros((4, 4), dtype=np.int32)
        # Empty world_state_v3 with all eight slots genuinely free.
        self.agent_grid = np.full((4, 4), -1, dtype=np.int32)
        self.slot_to_agent_id = np.full(8, -1, dtype=np.int64)
        self.slot_tokens = np.zeros(8, dtype=np.int64)
        self.agent_world_alive_by_slot = np.zeros(8, dtype=np.bool_)
        self.agent_pos_y_by_slot = np.full(8, -1, dtype=np.int64)
        self.agent_pos_x_by_slot = np.full(8, -1, dtype=np.int64)
        self.biome_grid = np.zeros((4, 4), dtype=np.int32)
        self.agent_pos_y = np.full((1,), -1, dtype=np.int32)
        self.agent_pos_x = np.full((1,), -1, dtype=np.int32)
        self.agent_alive = np.zeros((1,), dtype=np.bool_)
        self.food_spawn_mult = 1.0
        self.action_cost_mult = 1.0
        self.rest_cost_mult = 1.0


class DummySim:
    def __init__(self, run_dir: Path, *, seed: int = 123) -> None:
        self.run_dir = str(run_dir)
        self.sim_cfg = DummySimCfg(seed=int(seed))
        self.env = DummyEnv()
        self.pop = DummyPop()
        self.control_plane = DummyControlPlane(seq=0)
        self.rng_manager = DummyRNGManager(seed=int(seed))
        self._control_plane_submission_sequence_number = 0
        self._last_rng_snapshot_v2 = self.rng_manager.capture_snapshot(generation_index=0)
        self.git_commit = self.sim_cfg.code_commit_hash

    # minimal hooks used by checkpoint apply
    def _ensure_bank(self) -> None:
        return

    def _mark_bank_dirty(self) -> None:
        return

    def _sync_bank_for_agents(self, *args, **kwargs) -> None:
        return

    def _sync_gru_bank_for_agents(self, *args, **kwargs) -> None:
        return

    # Replay path: call installed _replay_hook at boundaries
    def run(self, start_gen: int = 0, skip_init: bool = False) -> None:
        # No stepping. We just simulate SafeBoundary transitions.
        gens = int(getattr(self.sim_cfg, "generations", 0) or 0)
        for g in range(int(start_gen), int(start_gen) + gens):
            # update rng snapshot deterministically (pre-command snapshot for next gen)
            self._last_rng_snapshot_v2 = self.rng_manager.capture_snapshot(generation_index=int(g) + 1)

            # call replay hook at SafeBoundary next_gen
            rh = getattr(self, "_replay_hook", None)
            if callable(rh):
                rh(int(g) + 1)


def test_checkpoint_bundle_roundtrip(tmp_path: Path) -> None:
    sim = DummySim(tmp_path / "run", seed=123)
    sim._last_rng_snapshot_v2 = sim.rng_manager.capture_snapshot(generation_index=1)
    # set a deterministic sequence number
    sim.control_plane.set_submission_sequence_number(7)

    bdir = tmp_path / "bundle_roundtrip"
    checkpoint_bundle_v2_save(sim, str(bdir), generation_index=1, strict_replay_mode=True)

    payload = checkpoint_bundle_v2_load(str(bdir), strict=True, expected_commit_hash=None)

    sim2 = DummySim(tmp_path / "run2", seed=123)
    checkpoint_bundle_v2_apply(sim2, payload, restore_rng=True)

    h1 = compute_safeboundary_hashes(sim)
    h2 = compute_safeboundary_hashes(sim2)
    for k in ["world_hash", "population_hash", "rng_snapshot_hash", "event_log_hash", "wal_hash"]:
        assert h1[k] == h2[k]
    assert sim2.control_plane.get_submission_sequence_number() == 7


def test_checkpoint_loader_rejects_pickle_or_unsupported_schema(tmp_path: Path) -> None:
    sim = DummySim(tmp_path / "run", seed=1)
    bdir = tmp_path / "bundle_bad"
    checkpoint_bundle_v2_save(sim, str(bdir), generation_index=1, strict_replay_mode=True)

    (bdir / "weights" / "bad.pickle").write_bytes(b"nope")
    with pytest.raises(CheckpointStrictError):
        checkpoint_bundle_v2_load(str(bdir), strict=True, expected_commit_hash=None)

    meta_p = bdir / "metadata.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["schema_version"] = "checkpoint_bundle_v999"
    meta_p.write_bytes(canonical_json_bytes(meta))
    with pytest.raises(CheckpointSchemaError):
        checkpoint_bundle_v2_load(str(bdir), strict=True, expected_commit_hash=None)


def test_checkpoint_strict_mode_commit_mismatch_reject(tmp_path: Path) -> None:
    sim = DummySim(tmp_path / "run", seed=2)
    bdir = tmp_path / "bundle_commit"
    checkpoint_bundle_v2_save(sim, str(bdir), generation_index=1, strict_replay_mode=True)

    meta_p = bdir / "metadata.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["code_commit_hash"] = "deadbeef"
    meta_p.write_bytes(canonical_json_bytes(meta))

    with pytest.raises(CheckpointStrictError):
        checkpoint_bundle_v2_load(str(bdir), strict=True, expected_commit_hash="cafebabe")


def test_submission_sequence_number_persisted_in_checkpoint_v2(tmp_path: Path) -> None:
    sim = DummySim(tmp_path / "run", seed=3)
    sim.control_plane.set_submission_sequence_number(42)

    bdir = tmp_path / "bundle_seq"
    checkpoint_bundle_v2_save(sim, str(bdir), generation_index=1, strict_replay_mode=True)

    payload = checkpoint_bundle_v2_load(str(bdir), strict=True, expected_commit_hash=None)
    assert int(payload["metadata"]["submission_sequence_number"]) == 42


def test_event_log_hash_in_checkpoint_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    sim = DummySim(run_dir, seed=4)

    # create deterministic events log
    _write_jsonl(run_dir / "events" / "command_events.jsonl", [{"schema_version": "command_event_v1", "i": 1}])

    bdir = tmp_path / "bundle_events"
    checkpoint_bundle_v2_save(sim, str(bdir), generation_index=1, strict_replay_mode=True)

    payload = checkpoint_bundle_v2_load(str(bdir), strict=True, expected_commit_hash=None)
    meta = payload["metadata"]
    assert str(meta.get("event_log_hash", ""))

    events_hash_txt = (bdir / "events_hash.txt").read_text(encoding="utf-8").strip()
    assert events_hash_txt == str(meta["event_log_hash"])


def test_canonical_json_stable_bytes_for_metadata(tmp_path: Path) -> None:
    sim = DummySim(tmp_path / "run", seed=5)
    bdir = tmp_path / "bundle_canon"
    checkpoint_bundle_v2_save(sim, str(bdir), generation_index=1, strict_replay_mode=True)

    raw = (bdir / "metadata.json").read_bytes()
    meta_obj = json.loads(raw.decode("utf-8"))
    assert raw == canonical_json_bytes(meta_obj)


def test_replay_engine_exact_hash_match(tmp_path: Path) -> None:
    run_dir = tmp_path / "runA"
    sim = DummySim(run_dir, seed=11)

    # Create determinism artifacts (events + wal) and reference hash log for gens 1..6
    _write_jsonl(run_dir / "events" / "command_events.jsonl", [{"schema_version": "command_event_v1", "i": 1}])
    _write_jsonl(run_dir / "wal" / "wal_000001.jsonl", [{"schema_version": "wal_record_v1", "i": 1}])

    # Build a bundle at generation 3
    bdir = run_dir / sim.sim_cfg.checkpoint_bundle_v2_subdir / "bundle_gen000003"
    checkpoint_bundle_v2_save(sim, str(bdir), generation_index=3, strict_replay_mode=True)

    # Build reference safeboundary hash log: identical state each gen (DummySim doesn't step).
    from simulation.safeboundary_hash_log import append_safeboundary_hash_log
    for gi in [1, 2, 3, 4, 5, 6]:
        sim._last_rng_snapshot_v2 = sim.rng_manager.capture_snapshot(generation_index=gi)
        append_safeboundary_hash_log(str(run_dir), gi, compute_safeboundary_hashes(sim))

    # Replay using a fresh sim instance
    sim2 = DummySim(run_dir, seed=11)
    sim2.sim_cfg.generations = 0
    replay_from_checkpoint_v2(sim2, bundle_dir=str(bdir), run_dir=str(run_dir), end_generation=6, strict=True)


def test_resume_equivalence_uninterrupted_vs_resume(tmp_path: Path) -> None:
    N = 6
    K = 3

    # Uninterrupted
    runA = tmp_path / "uninterrupted"
    simA = DummySim(runA, seed=99)
    simA.sim_cfg.generations = N
    _write_jsonl(runA / "events" / "command_events.jsonl", [{"schema_version": "command_event_v1", "i": 1}])
    _write_jsonl(runA / "wal" / "wal_000001.jsonl", [{"schema_version": "wal_record_v1", "i": 1}])
    simA.run(start_gen=0, skip_init=False)

    # Resume run: first K gens + checkpoint
    runB = tmp_path / "resume"
    simB1 = DummySim(runB, seed=99)
    simB1.sim_cfg.generations = K
    _write_jsonl(runB / "events" / "command_events.jsonl", [{"schema_version": "command_event_v1", "i": 1}])
    _write_jsonl(runB / "wal" / "wal_000001.jsonl", [{"schema_version": "wal_record_v1", "i": 1}])
    simB1.run(start_gen=0, skip_init=False)

    bdir = runB / simB1.sim_cfg.checkpoint_bundle_v2_subdir / f"bundle_gen{K:06d}"
    checkpoint_bundle_v2_save(simB1, str(bdir), generation_index=K, strict_replay_mode=True)

    payload = checkpoint_bundle_v2_load(str(bdir), strict=True, expected_commit_hash=None)

    # "Restart"
    simB2 = DummySim(runB, seed=99)
    checkpoint_bundle_v2_apply(simB2, payload, restore_rng=True)
    simB2.sim_cfg.generations = N - K
    simB2.run(start_gen=K, skip_init=True)

    assert _sha256_file(runA / "events" / "command_events.jsonl") == _sha256_file(runB / "events" / "command_events.jsonl")
    assert _sha256_file(runA / "wal" / "wal_000001.jsonl") == _sha256_file(runB / "wal" / "wal_000001.jsonl")

    hA = compute_safeboundary_hashes(simA)
    hB = compute_safeboundary_hashes(simB2)
    for k in ["world_hash", "population_hash", "rng_snapshot_hash", "event_log_hash", "wal_hash", "boundary_metrics_hash"]:
        assert hA[k] == hB[k]


def test_replay_rejects_duplicate_and_unobserved_boundaries(tmp_path: Path) -> None:
    from simulation.safeboundary_hash_log import append_safeboundary_hash_log

    root = tmp_path / "source"
    source = DummySim(root)
    bundle = root / "boundary"
    checkpoint_bundle_v2_save(source, str(bundle), generation_index=1)
    append_safeboundary_hash_log(str(root), 2, compute_safeboundary_hashes(source))
    target = DummySim(root)
    target.run = lambda **kwargs: None
    with pytest.raises(ReplayMismatch, match="missing_boundary"):
        replay_from_checkpoint_v2(target, bundle_dir=str(bundle), run_dir=str(root), end_generation=2)
    assert not hasattr(target, "_replay_hook")
    append_safeboundary_hash_log(str(root), 2, compute_safeboundary_hashes(source))
    with pytest.raises(CheckpointStrictError, match="invalid SafeBoundary"):
        replay_from_checkpoint_v2(target, bundle_dir=str(bundle), run_dir=str(root), end_generation=2)


@pytest.mark.parametrize("historical", [False, True])
def test_production_replay_actually_compares_world_and_propagates_failures(
    tmp_path: Path, historical: bool
) -> None:
    from simulation.rng_manager import MUTATION_PY_FOLDED_U32, MUTATION_PY_U64
    from tests.regression.test_checkpoint_rng_integrity import _epoch_runner

    root = tmp_path / "source"
    epoch = MUTATION_PY_FOLDED_U32 if historical else MUTATION_PY_U64
    source = _epoch_runner(root, epoch, 42)
    if historical:
        # Reproduce records written before the seed epoch was explicit.
        capture = source.rng_manager.capture_snapshot

        def archived_snapshot(generation_index=None):
            snapshot = capture(generation_index=generation_index)
            del snapshot["mutation_py_derivation"]
            return snapshot

        source.rng_manager.capture_snapshot = archived_snapshot
    source.sim_cfg.generations = 2
    source.sim_cfg.safeboundary_hash_log_enable = True
    source.sim_cfg.checkpoint_bundle_v2_period_gen = 1
    source.run()
    bundle = root / "checkpoint_bundles_v2" / "bundle_gen000001"
    log = root / "hashes" / "safeboundary_hashes.jsonl"
    original = log.read_bytes()

    target = _epoch_runner(tmp_path / "replay", MUTATION_PY_U64, 42)
    target.sim_cfg.safeboundary_hash_log_enable = True
    replay_from_checkpoint_v2(target, bundle_dir=str(bundle), run_dir=str(root), end_generation=2)
    assert target.rng_manager.mutation_py_derivation == epoch
    assert target.sim_cfg.mutation_py_derivation == epoch
    assert log.read_bytes() == original
    assert not (tmp_path / "replay" / "hashes" / log.name).exists()
    assert not hasattr(target, "_replay_hook")

    records = [json.loads(row) for row in original.splitlines()]
    assert records[-1]["generation_index"] == 2
    initial = next(row for row in records if row["generation_index"] == 1)
    original_wal = initial["wal_hash"]
    initial["wal_hash"] = "1" * 64
    _write_jsonl(log, records)
    other = _epoch_runner(tmp_path / "other", MUTATION_PY_U64, 42)
    with pytest.raises(ReplayMismatch, match="EVENT_ORDER_MISMATCH"):
        replay_from_checkpoint_v2(other, bundle_dir=str(bundle), run_dir=str(root), end_generation=2)
    assert other.rng_manager.mutation_py_derivation == MUTATION_PY_U64
    initial["wal_hash"] = original_wal
    records[-1]["world_hash"] = "0" * 64
    _write_jsonl(log, records)
    other = _epoch_runner(tmp_path / "other", MUTATION_PY_U64, 42)
    with pytest.raises(ReplayMismatch, match="WORLD_MISMATCH"):
        replay_from_checkpoint_v2(other, bundle_dir=str(bundle), run_dir=str(root), end_generation=2)
    assert not hasattr(other, "_replay_hook")
