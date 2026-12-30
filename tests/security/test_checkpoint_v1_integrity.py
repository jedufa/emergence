"""Integrity checks on locally generated, explicitly trusted v1 fixtures."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from simulation import checkpoint
from tests.harnesses.phase3_resume.verify.test_phase3_checkpoint_replay import DummySim


@pytest.fixture
def enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EIEL_ALLOW_CHECKPOINT_V1", "1")
    return DummySim(tmp_path / "source"), tmp_path / "legacy"


def test_v1_trusted_load_apply_and_manager_failure(enabled, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, bundle = enabled
    checkpoint.checkpoint_save(source, str(bundle))
    payload = checkpoint.checkpoint_load(str(bundle), trusted=True)
    target = DummySim(tmp_path / "target", seed=1)
    checkpoint.checkpoint_apply(target, payload)
    assert source.rng_manager.seed == target.rng_manager.seed
    assert payload["rng_snapshot_v2"] == source._last_rng_snapshot_v2

    def fail(_):
        raise RuntimeError("snapshot refused")

    monkeypatch.setattr(target.rng_manager, "apply_snapshot_dict", fail)
    with pytest.raises(RuntimeError, match="snapshot refused"):
        checkpoint.checkpoint_apply(target, payload)


def test_v1_legacy_global_failure_reaches_caller(enabled) -> None:
    sim, bundle = enabled
    sim.rng_manager = sim._last_rng_snapshot_v2 = None
    checkpoint.checkpoint_save(sim, str(bundle))
    payload = checkpoint.checkpoint_load(str(bundle), trusted=True)
    checkpoint.checkpoint_apply(sim, payload)
    payload["rng"].pop("python_random_global")
    with pytest.raises(ValueError, match="incomplete legacy RNG"):
        checkpoint.checkpoint_apply(sim, payload)


@pytest.mark.parametrize("defect", ["sha", "size", "omit", "bool_version", "rng_deleted", "rng_schema"])
def test_v1_manifest_and_rng_are_required_before_apply(enabled, defect: str) -> None:
    sim, bundle = enabled
    checkpoint.checkpoint_save(sim, str(bundle))
    path = bundle / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    manifest = meta["file_manifest"]
    if defect == "sha":
        manifest["world.npz"]["sha256"] = ""
    elif defect == "size":
        manifest["world.npz"]["bytes"] = True
    elif defect == "omit":
        del manifest["agents.npz"]
    elif defect == "bool_version":
        meta["checkpoint_version"] = True
    elif defect == "rng_deleted":
        (bundle / "rng_snapshot_v2.json").unlink()
        del manifest["rng_snapshot_v2.json"]
    else:
        rng = bundle / "rng_snapshot_v2.json"
        rng.write_text("{}", encoding="utf-8")
        manifest[rng.name].update(bytes=2, sha256=checkpoint._sha256_file(str(rng)))
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest|hash|byte count|checkpoint_version|RNG"):
        checkpoint.checkpoint_load(str(bundle), trusted=True)


def test_v1_failed_save_preserves_previous_and_removes_staging(enabled, monkeypatch: pytest.MonkeyPatch) -> None:
    sim, bundle = enabled
    checkpoint.checkpoint_save(sim, str(bundle))
    before = {p.name: p.read_bytes() for p in bundle.iterdir()}

    def fail(*_):
        raise OSError("test write error")

    monkeypatch.setattr(checkpoint, "_save_rng", fail)
    with pytest.raises(OSError, match="test write error"):
        checkpoint.checkpoint_save(sim, str(bundle))
    assert {p.name: p.read_bytes() for p in bundle.iterdir()} == before
    assert not list(bundle.parent.glob(".legacy.tmp-*"))
