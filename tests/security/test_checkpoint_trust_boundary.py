from __future__ import annotations

import json
from pathlib import Path

import pytest

from simulation.checkpoint import checkpoint_load
from simulation.checkpoint_trust import (
    UntrustedCheckpointArtifactError,
    checkpoint_trust_policy,
    require_trusted_checkpoint_artifact,
)


def test_checkpoint_trust_policy_is_deterministic(tmp_path: Path) -> None:
    artifact = tmp_path / "checkpoint"
    first = checkpoint_trust_policy(artifact, trusted=True, loader="test-loader", reason="local replay")
    second = checkpoint_trust_policy(artifact, trusted=True, loader="test-loader", reason="local replay")

    assert first == second
    assert first.trusted is True
    assert first.loader == "test-loader"


def test_untrusted_checkpoint_artifact_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(UntrustedCheckpointArtifactError, match="requires trusted=True"):
        require_trusted_checkpoint_artifact(tmp_path, trusted=False, loader="legacy loader")


def test_legacy_v1_checkpoint_requires_explicit_trust_even_with_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "legacy_v1"
    ckpt.mkdir()
    (ckpt / "meta.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    monkeypatch.setenv("EIEL_ALLOW_CHECKPOINT_V1", "1")

    with pytest.raises(UntrustedCheckpointArtifactError, match="checkpoint v1 legacy loader"):
        checkpoint_load(str(ckpt))


@pytest.mark.parametrize("flag", ["false", "true", 1, [True], object()])
def test_legacy_loader_requires_literal_boolean_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag,
) -> None:
    monkeypatch.setenv("EIEL_ALLOW_CHECKPOINT_V1", "1")
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(UntrustedCheckpointArtifactError):
        checkpoint_load(str(tmp_path), trusted=flag)


def test_v2_python_random_state_reads_portable_and_historical_primitive_rows() -> None:
    import pickle
    import random

    from simulation.checkpoint_bundle_v2 import _decode_python_random_state

    version, words, gaussian = random.Random(135).getstate()
    row = {
        "schema_version": "python_random_state_v1",
        "version": version,
        "words": list(words),
        "gaussian": gaussian,
    }
    assert _decode_python_random_state({"python_random_state_v1": row}) == (version, words, gaussian)
    legacy = {
        "schema_version": "python_random_state_v1",
        "pickle_hex": pickle.dumps((version, words, gaussian), protocol=5).hex(),
    }
    assert _decode_python_random_state({"python_random_state_v1": legacy}) == (version, words, gaussian)


def test_v2_python_random_state_rejects_non_state_legacy_rows() -> None:
    import pickle

    from simulation.checkpoint_bundle_v2 import CheckpointStrictError, _decode_python_random_state

    with pytest.raises(CheckpointStrictError, match="invalid Python random state"):
        _decode_python_random_state({"python_random_state_v1": {
            "schema_version": "python_random_state_v1",
            "pickle_hex": pickle.dumps({"not": "an MT state"}, protocol=5).hex(),
        }})


@pytest.mark.parametrize("protocol", [4, 5])
def test_v2_historical_rng_state_is_read_as_literals_only(protocol: int, monkeypatch: pytest.MonkeyPatch) -> None:
    import pickle
    import random

    from simulation.checkpoint_bundle_v2 import CheckpointStrictError, _decode_python_random_state

    rng = random.Random(900)
    rng.gauss(0, 1)
    state = rng.getstate()
    data = pickle.dumps(state, protocol=protocol)
    monkeypatch.setattr(pickle, "loads", lambda *_: pytest.fail("unpickler called"))

    def decode(payload: bytes) -> tuple | None:
        return _decode_python_random_state({"python_random_state_v1": {
            "schema_version": "python_random_state_v1",
            "pickle_hex": payload.hex(),
        }})

    assert decode(data) == state
    for malformed in (data[:-1], data + b"\x00", data[:3] + bytes(8) + data[11:]):
        with pytest.raises(CheckpointStrictError, match="invalid Python random state"):
            decode(malformed)
    with pytest.raises(CheckpointStrictError, match="invalid Python random state"):
        _decode_python_random_state({"python_random_state_v1": None})
