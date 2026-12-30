"""Integrity and rollback checks for v2 checkpoint bundles."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from simulation.checkpoint_bundle_v2 import (
    CheckpointStrictError,
    _apply_bank_state,
    _apply_env_rng_state,
    _apply_rng_snapshot,
    _export_bank_state,
    _export_rng_snapshot,
    checkpoint_bundle_v2_apply,
    checkpoint_bundle_v2_load,
    checkpoint_bundle_v2_save,
)
from tests.evolvability.phase_e.test_e1_metrics_engine import _capture_main_fp, _make_sim


def test_late_restore_failure_rolls_back_globals_and_numpy_islands(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = SimpleNamespace(np_rng=np.random.default_rng(99))
    snapshot = _export_rng_snapshot(sim, generation_index=0)
    snapshot["python_random_state_v1"]["words"] = list(random.Random(27).getstate()[1])
    snapshot["numpy_random_state_v1"]["pos"] = 1
    snapshot["torch_rng_state_v1"]["cpu_hex"] = (
        torch.Generator(device="cpu").manual_seed(7).get_state().numpy().tobytes().hex()
    )
    snapshot["runner_np_rng_state_v1"]["bitgen_state"] = np.random.default_rng(20).bit_generator.state
    before = _export_rng_snapshot(sim, generation_index=0)

    def fail(_):
        raise RuntimeError("test manager refused snapshot")

    sim.rng_manager = SimpleNamespace(apply_snapshot_dict=fail)
    monkeypatch.setenv("EIEL_STRICT_DETERMINISM", "1")
    with pytest.raises(CheckpointStrictError, match="RNG snapshot restore failed"):
        _apply_rng_snapshot(sim, snapshot)
    del sim.rng_manager
    assert _export_rng_snapshot(sim, generation_index=0) == before


def test_restore_never_skips_corrupt_rng_records(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = SimpleNamespace()
    snapshot = _export_rng_snapshot(sim, generation_index=0)
    monkeypatch.setenv("EIEL_STRICT_DETERMINISM", "1")
    for key in ("python_random_state_v1", "torch_rng_state_v1", "numpy_random_state_v1"):
        for bad in (None, {}, {"schema_version": ""}):
            with pytest.raises(CheckpointStrictError):
                _apply_rng_snapshot(sim, {**snapshot, key: bad})
    for key, field, value in (
        ("python_random_state_v1", "words", []),
        ("torch_rng_state_v1", "cpu_hex", "00"),
        ("torch_rng_state_v1", "cuda_hex_list", ["00"]),
        ("numpy_random_state_v1", "keys_hex", "gg"),
        ("numpy_random_state_v1", "pos", True),
        ("numpy_random_state_v1", "cached_gaussian", float("inf")),
    ):
        bad = copy.deepcopy(snapshot)
        bad[key][field] = value
        with pytest.raises(CheckpointStrictError):
            _apply_rng_snapshot(sim, bad)
    with pytest.raises(CheckpointStrictError, match="environment RNG"):
        _apply_env_rng_state(SimpleNamespace(rng=None), {})
    assert _export_rng_snapshot(sim, generation_index=0) == snapshot


def test_capture_failure_is_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail():
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(torch, "get_rng_state", fail)
    with pytest.raises(CheckpointStrictError, match="capture RNG"):
        _export_rng_snapshot(SimpleNamespace(), generation_index=0)


def test_bank_rejects_missing_or_incorrect_digest_nonfinite_bytes_and_wrong_width() -> None:
    source = SimpleNamespace(_Hmem=torch.ones((2, 3)), _gru_inited=True, _gru_hidden=3)
    target = SimpleNamespace(_Hmem=torch.zeros((2, 3)))
    state = _export_bank_state(source)
    for digest in ("", "0" * 64, None):
        malformed = copy.deepcopy(state)
        malformed["_Hmem"]["sha256"] = digest
        with pytest.raises(CheckpointStrictError, match="sha256"):
            _apply_bank_state(target, malformed)
    raw = np.full((2, 3), np.nan, dtype=np.float32).tobytes()
    malformed = copy.deepcopy(state)
    malformed["_Hmem"].update(data_hex=raw.hex(), sha256=hashlib.sha256(raw).hexdigest())
    with pytest.raises(CheckpointStrictError, match="recurrent bank memory"):
        _apply_bank_state(target, malformed)
    with pytest.raises(CheckpointStrictError, match="metadata"):
        _apply_bank_state(target, {**state, "_gru_hidden": 8})
    assert not target._Hmem.any()
    _apply_bank_state(target, state)
    assert torch.equal(target._Hmem, source._Hmem)


def test_public_apply_propagates_final_rng_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim = _make_sim(tmp_path, seed=40, generations=1)
    sim.run(start_gen=0, skip_init=False)
    bundle = tmp_path / "checkpoint"
    checkpoint_bundle_v2_save(sim, str(bundle), generation_index=1)
    payload = checkpoint_bundle_v2_load(str(bundle))
    target = _make_sim(tmp_path / "new", seed=40, generations=1)
    payload["rng_snapshot_v2"]["streams"]["policy"]["states"]["torch_cpu_state"] = "00"
    monkeypatch.setenv("EIEL_STRICT_DETERMINISM", "1")
    with pytest.raises(CheckpointStrictError, match="RNG snapshot restore failed"):
        checkpoint_bundle_v2_apply(target, payload)


def _epoch_runner(root: Path, epoch: str, seed: int):
    from env.env_config import EnvConfig
    from evolution.population_pkg.population_config import PopConfig
    from simulation.metrics_pkg.noop_loggers import NoOpMetricsLogger
    from simulation.runner import SimulationRunner
    from simulation.runner_pkg.runner_config import SimConfig

    cfg = SimConfig(
        generations=1, steps_per_generation=4, seed=seed, device="cpu",
        bank_device="cpu", behavior_log_enable=False, policy_deterministic_actions=True,
    )
    cfg.mutation_py_derivation = epoch
    return SimulationRunner(
        env_cfg=EnvConfig(width=10, height=10), pop_cfg=PopConfig(population_size=8),
        sim_cfg=cfg, logger=NoOpMetricsLogger(), run_dir=str(root), perf=False,
    )


@pytest.mark.parametrize("historical", [False, True])
def test_seed_epoch_resume_is_exact_across_split(tmp_path: Path, historical: bool) -> None:
    from simulation.rng_manager import MUTATION_PY_FOLDED_U32, MUTATION_PY_U64

    old, new = MUTATION_PY_FOLDED_U32, MUTATION_PY_U64
    epoch = old if historical else new
    source = _epoch_runner(tmp_path / "source", epoch, (1 << 35) + 71)
    source.run(start_gen=0, skip_init=False)
    bundle = tmp_path / "checkpoint"
    checkpoint_bundle_v2_save(source, str(bundle), generation_index=1)
    payload = checkpoint_bundle_v2_load(str(bundle))
    rng = payload["rng_snapshot_v2"]
    assert rng["mutation_py_derivation"] == epoch
    assert _export_rng_snapshot(source, generation_index=1) == rng
    if historical:
        # Original V2 records stored all generator state without a derivation tag.
        del rng["mutation_py_derivation"]

    def continuation(runner):
        manager = runner.rng_manager
        return (
            [manager.mutation_py.random() for _ in range(71)],
            manager.mutation_np.integers(0, 100, size=17).tolist(),
            random.random(), np.random.random(), torch.rand(3).tolist(),
            _export_rng_snapshot(runner, generation_index=1),
        )

    expected = continuation(source)
    target = _epoch_runner(tmp_path / "target", new if historical else old, 44)
    target._last_rng_snapshot_v2 = target.rng_manager.capture_snapshot(generation_index=99)
    target._last_safe_boundary_next_gen = 99
    for wrong_generation in (True, 0, 2):
        stale = {**rng, "generation_index": wrong_generation}
        with pytest.raises(CheckpointStrictError, match="RNG snapshot generation"):
            checkpoint_bundle_v2_apply(target, {**payload, "rng_snapshot_v2": stale})
        assert target._last_rng_snapshot_v2["generation_index"] == 99
    checkpoint_bundle_v2_apply(target, payload)
    assert target._last_safe_boundary_next_gen == 1
    assert target._last_rng_snapshot_v2 == source._last_rng_snapshot_v2
    assert target.sim_cfg.seed == target.rng_manager.global_seed == (1 << 35) + 71
    assert target.sim_cfg.mutation_py_derivation == target.rng_manager.mutation_py_derivation == epoch
    assert continuation(target) == expected


def test_strict_verification_failure_rewinds_even_after_rng_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import simulation.checkpoint_bundle_v2 as bundle
    from simulation.rng_manager import MUTATION_PY_FOLDED_U32, MUTATION_PY_U64

    source = _epoch_runner(tmp_path / "source", MUTATION_PY_FOLDED_U32, 71)
    source.run(start_gen=0, skip_init=False)
    path = tmp_path / "checkpoint"
    checkpoint_bundle_v2_save(source, str(path), generation_index=1)
    payload = checkpoint_bundle_v2_load(str(path))
    target = _epoch_runner(tmp_path / "target", MUTATION_PY_U64, 44)
    target.run(start_gen=0, skip_init=False)
    before = _capture_main_fp(target)
    before_rng = _export_rng_snapshot(target, generation_index=1)
    before_bank = _export_bank_state(target)
    grid = target.env.grid
    agents = target.pop.agents
    mutation = target.rng_manager.mutation_py
    reached = []

    def final_check(runner, *_args, **_kwargs):
        reached.append((runner.sim_cfg.seed, runner.rng_manager.mutation_py_derivation))
        raise RuntimeError("late validation failure")

    monkeypatch.setenv("EIEL_STRICT_DETERMINISM", "1")
    monkeypatch.setenv("EIEL_RESIDENT_RUNTIME_STATE_V2_STRICT_APPLY_VERIFY", "1")
    monkeypatch.setattr(bundle, "_verify_resident_runtime_state_v2_against_sim", final_check)
    with pytest.raises(CheckpointStrictError, match="verification failed"):
        checkpoint_bundle_v2_apply(target, payload)
    assert reached == [(71, MUTATION_PY_FOLDED_U32)]
    assert target.sim_cfg.seed == 44
    assert target.sim_cfg.mutation_py_derivation == MUTATION_PY_U64
    assert target.env.grid is grid and target.pop.agents is agents
    assert target.rng_manager.mutation_py is mutation
    assert _export_rng_snapshot(target, generation_index=1) == before_rng
    assert _export_bank_state(target) == before_bank
    after = _capture_main_fp(target)
    assert after["agents"] == before["agents"]
    for field in before["env"]:
        np.testing.assert_array_equal(after["env"][field], before["env"][field])


@pytest.mark.parametrize("stage", [
    "_apply_runner_state", "_apply_metrics_state", "phase_e_e1", "_apply_bank_state",
])
def test_strict_component_failure_rewinds_populated_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    import simulation.checkpoint_bundle_v2 as bundle
    from simulation.metrics_pkg.metrics_logger import MetricsLogger
    from simulation.metrics_pkg.phase_e_metrics_engine import PhaseEMetricsEngine

    # A strict checkpoint must retain its guarantees even without the process flag.
    if stage == "_apply_metrics_state":
        monkeypatch.delenv("EIEL_STRICT_DETERMINISM", raising=False)
    else:
        monkeypatch.setenv("EIEL_STRICT_DETERMINISM", "1")
    source = _make_sim(tmp_path / "source", seed=40, generations=1)
    source.run(start_gen=0, skip_init=False)
    source.logger = MetricsLogger(str(tmp_path / "source"))
    source.logger.lineage.state.collapse_streak = 3
    path = str(tmp_path / "checkpoint")
    checkpoint_bundle_v2_save(source, path, generation_index=1, strict_replay_mode=True)
    payload = checkpoint_bundle_v2_load(path, strict=True)
    assert payload["metadata"]["strict_replay_mode"] is True
    assert payload["metrics_state"]["phase_e_e1_state"]

    target = _make_sim(tmp_path / "target", seed=44, generations=1)
    target.run(start_gen=0, skip_init=False)
    target.logger = MetricsLogger(str(tmp_path / "target"))
    target.logger.lineage.state.collapse_streak = 93
    target.logger._collapse_streak = 4
    target._shock_cooldown_rem = 8
    engine = target._phase_e_metrics_engine
    before = _capture_main_fp(target)
    metrics = bundle._export_metrics_state(target)
    runner = bundle._export_runner_state(target)
    rng = _export_rng_snapshot(target, generation_index=1)
    bank = _export_bank_state(target)
    reached = []

    def interrupt_restore(component, *args, **kwargs):
        reached.append(stage)
        if stage == "phase_e_e1":
            # Mutate previously populated state in place before the component fails.
            component._neutrality_history.clear()
            component._taxonomy_counts["collapse"] += 1
        raise CheckpointStrictError("intentional restore failure")

    if stage == "phase_e_e1":
        monkeypatch.setattr(PhaseEMetricsEngine, "restore_state", interrupt_restore)
    else:
        monkeypatch.setattr(bundle, stage, interrupt_restore)
    with pytest.raises(CheckpointStrictError, match="intentional restore failure"):
        checkpoint_bundle_v2_apply(target, payload)

    assert reached == [stage]
    assert target.sim_cfg.seed == 44
    assert target._phase_e_metrics_engine is engine
    assert bundle._export_metrics_state(target) == metrics
    assert bundle._export_runner_state(target) == runner
    assert _export_rng_snapshot(target, generation_index=1) == rng
    assert _export_bank_state(target) == bank
    after = _capture_main_fp(target)
    assert after["agents"] == before["agents"]
    for field in before["env"]:
        np.testing.assert_array_equal(after["env"][field], before["env"][field])


def test_strict_checkpoint_continues_like_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import simulation.checkpoint_bundle_v2 as bundle

    monkeypatch.setenv("EIEL_STRICT_DETERMINISM", "1")
    source = _make_sim(tmp_path / "source", seed=40, generations=2)
    source.sim_cfg.checkpoint_bundle_v2_period_gen = 1
    source.run(start_gen=0, skip_init=False)
    checkpoints = tmp_path / "source" / "checkpoint_bundles_v2"
    split = checkpoint_bundle_v2_load(str(checkpoints / "bundle_gen000001"), strict=True)
    resumed = _make_sim(tmp_path / "resumed", seed=44, generations=1)
    resumed.sim_cfg.checkpoint_bundle_v2_period_gen = 1
    checkpoint_bundle_v2_apply(resumed, split)
    assert resumed.sim_cfg.seed == 40
    assert split["metrics_state"]["phase_e_e1_state"]["seen_first_gen"]
    assert bundle._export_metrics_state(resumed) == split["metrics_state"]
    resumed.run(start_gen=1, skip_init=True)

    expected = checkpoints / "bundle_gen000002"
    actual = tmp_path / "resumed" / "checkpoint_bundles_v2" / "bundle_gen000002"
    for field in (
        "world", "population", "runner_state", "metrics_state", "rng_snapshot_v2",
        "bank_state", "resident_runtime_state_v2", "control_plane",
    ):
        filename = f"{field}.json"
        assert (actual / filename).read_bytes() == (expected / filename).read_bytes(), field


def test_strict_save_refuses_to_drop_live_phase_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _make_sim(tmp_path / "source", seed=40, generations=1)
    source.run(start_gen=0, skip_init=False)
    path = tmp_path / "checkpoint"
    cause = RuntimeError("metrics unavailable")

    def fail():
        raise cause

    monkeypatch.setattr(source._phase_e_metrics_engine, "export_state", fail)
    with pytest.raises(CheckpointStrictError, match="phase_e_e1_state") as exc:
        checkpoint_bundle_v2_save(source, str(path), generation_index=1, strict_replay_mode=True)
    assert exc.value.__cause__ is cause
    assert not path.exists()


def test_runtime_strictness_and_explicit_best_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import simulation.checkpoint_bundle_v2 as bundle

    monkeypatch.delenv("DEBUG_DETERMINISM", raising=False)
    monkeypatch.delenv("EIEL_STRICT_DETERMINISM", raising=False)
    source = _make_sim(tmp_path / "source", seed=40, generations=1)
    source.run(start_gen=0, skip_init=False)
    path = str(tmp_path / "checkpoint")
    checkpoint_bundle_v2_save(source, path, generation_index=1, strict_replay_mode=False)
    target = _make_sim(tmp_path / "target", seed=44, generations=1)
    cause = RuntimeError("runner import interrupted")

    def fail(*args, **kwargs):
        raise cause

    monkeypatch.setattr(bundle, "_apply_runner_state", fail)
    monkeypatch.setenv("EIEL_STRICT_DETERMINISM", "1")
    with pytest.raises(CheckpointStrictError, match="runner_state") as exc:
        checkpoint_bundle_v2_apply(target, checkpoint_bundle_v2_load(path))
    assert exc.value.__cause__ is cause
    assert target.sim_cfg.seed == 44
    monkeypatch.delenv("EIEL_STRICT_DETERMINISM")
    checkpoint_bundle_v2_apply(target, checkpoint_bundle_v2_load(path))
    assert target.sim_cfg.seed == 40


def test_strict_phase_metrics_are_independent_of_the_logger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import simulation.checkpoint_bundle_v2 as bundle
    from simulation.metrics_pkg.phase_e_metrics_engine import (
        PhaseEFailureTaxonomyEngine, PhaseEMetricsEngine,
    )

    sim = SimpleNamespace(run_dir=str(tmp_path))
    # A legacy record without optional phase data must not create either engine.
    bundle._apply_metrics_state(sim, {"collapse_streak": 0}, strict=True)
    assert not hasattr(sim, "_phase_e_metrics_engine")
    assert not hasattr(sim, "_phase_e_failure_taxonomy_engine")

    e1 = PhaseEMetricsEngine(str(tmp_path))
    e1._neutrality_history = [0.25, 0.125]
    e2 = PhaseEFailureTaxonomyEngine(str(tmp_path))
    e2._stagnation_streak = 3
    saved = {"phase_e_e1_state": e1.export_state(), "phase_e_e2_state": e2.export_state()}
    bundle._apply_metrics_state(sim, saved, strict=True)
    assert sim._phase_e_metrics_engine.export_state() == saved["phase_e_e1_state"]
    assert sim._phase_e_failure_taxonomy_engine.export_state() == saved["phase_e_e2_state"]
    for engine, field in ((PhaseEMetricsEngine, "phase_e_e1_state"),
                          (PhaseEFailureTaxonomyEngine, "phase_e_e2_state")):
        with monkeypatch.context() as patch:
            patch.setattr(engine, "restore_state", lambda self, state: None)
            with pytest.raises(CheckpointStrictError, match=field):
                bundle._apply_metrics_state(SimpleNamespace(run_dir=str(tmp_path)), saved, strict=True)


def test_strict_runner_rejects_bad_array_digest_and_ancestry_schema() -> None:
    import simulation.checkpoint_bundle_v2 as bundle

    array = {"shape": [1], "dtype": "int8", "data_hex": "00", "sha256": "0" * 64}
    with pytest.raises(CheckpointStrictError, match="sha256 mismatch"):
        bundle._apply_runner_state(SimpleNamespace(), {"_drive_hunger": array}, strict=True)
    with pytest.raises(CheckpointStrictError, match="RECOMB72_LIVE_CHECKPOINT_SCHEMA_MISMATCH"):
        bundle._apply_runner_state(
            SimpleNamespace(), {"recomb72_live_audit_state": {"schema_version": "wrong"}},
            strict=True,
        )


def test_strict_restore_cannot_discard_saved_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import simulation.checkpoint_bundle_v2 as bundle
    from simulation.metrics_pkg.metrics_logger import MetricsLogger
    from simulation.metrics_pkg.noop_loggers import NoOpMetricsLogger

    logger = MetricsLogger(str(tmp_path))
    logger.lineage.state.collapse_streak = 13
    saved = logger.export_state()
    for incompatible in (None, NoOpMetricsLogger()):
        with pytest.raises(CheckpointStrictError, match="restorable logger"):
            bundle._apply_metrics_state(SimpleNamespace(logger=incompatible), saved, strict=True)
    logger.lineage.state.collapse_streak = 0
    monkeypatch.setattr(logger.lineage, "restore_state", lambda state: None)
    with pytest.raises(CheckpointStrictError, match="theme5_lineage_state"):
        bundle._apply_metrics_state(SimpleNamespace(logger=logger), saved, strict=True)
