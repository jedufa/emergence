"""Transactional strict restore of tracked RNG streams."""
from __future__ import annotations

import json

import pytest

from simulation.rng_manager import DeterminismViolationError, RNGManager, _seed_for_stream


@pytest.fixture
def managers(monkeypatch: pytest.MonkeyPatch):
    # The public distribution omits the private RNG draw-budget files. Exercise
    # strict *restore* independently of the separate strict boot contract.
    monkeypatch.delenv("EIEL_STRICT_DETERMINISM", raising=False)
    monkeypatch.delenv("DEBUG_DETERMINISM", raising=False)
    source = RNGManager(global_seed=18)
    source.policy_py.gauss(0, 1)
    source.mutation_np.random(2)
    target = RNGManager(global_seed=726)
    target.stress_py.random()
    monkeypatch.setenv("EIEL_STRICT_DETERMINISM", "1")
    return source, target


def test_restore_preserves_handles_seed_indices_and_next_draws(managers) -> None:
    source, target = managers
    handle = target.policy_py
    snapshot = json.loads(json.dumps(source.capture_snapshot(generation_index=3)))
    target.apply_snapshot_dict(snapshot)
    assert target.policy_py is handle
    assert target.capture_snapshot(generation_index=3) == snapshot
    assert target.global_seed == source.global_seed
    for name in target._ALLOWED_STREAMS:
        assert target._streams[name].stream_seed == _seed_for_stream(source.global_seed, name)
    assert handle.gauss(0, 1) == source.policy_py.gauss(0, 1)
    assert target.mutation_np.random() == source.mutation_np.random()


@pytest.mark.parametrize("defect", [
    "schema", "no_streams", "missing_stream", "wrong_id", "negative", "boolean",
    "py", "numpy", "torch", "cuda", "seed",
])
def test_bad_stream_is_rejected_without_rewinding_others(managers, defect: str) -> None:
    source, target = managers
    old = target.capture_snapshot()
    indices = target.indices_snapshot()
    snapshot = source.capture_snapshot()
    last = snapshot["streams"]["stress"]
    if defect == "schema":
        snapshot["schema_version"] = ""
    elif defect == "no_streams":
        snapshot.pop("streams")
    elif defect == "missing_stream":
        snapshot["streams"].pop("mutation")
    elif defect == "wrong_id":
        last["stream_id"] = "policy"
    elif defect == "negative":
        last["indices"]["py"] = -1
    elif defect == "boolean":
        last["indices"]["np"] = True
    elif defect == "py":
        last["states"]["py_state"] = []
    elif defect == "numpy":
        last["states"]["np_state"] = {}
    elif defect == "torch":
        last["states"]["torch_cpu_state"] = "00"
    elif defect == "cuda":
        last["states"]["torch_cuda_state"]["cuda:999"] = "00"
    elif defect == "seed":
        snapshot["global_seed"] = True
    with pytest.raises(DeterminismViolationError, match="DET_RNG_SNAPSHOT"):
        target.apply_snapshot_dict(snapshot)
    assert target.capture_snapshot() == old
    assert target.indices_snapshot() == indices


def test_unknown_names_do_not_redirect_draws_to_policy(managers, monkeypatch: pytest.MonkeyPatch) -> None:
    _, target = managers
    monkeypatch.delenv("EIEL_STRICT_DETERMINISM")
    previous = target.capture_snapshot()
    with pytest.raises(DeterminismViolationError, match="DET_RNG_UNKNOWN_STREAM"):
        target.py_rng("not-a-stream")
    assert target.py_rng("env") is target.policy_py
    assert target.py_rng("evolution") is target.mutation_py
    assert target.capture_snapshot() == previous


def test_tracked_torch_generator_rejects_empty_or_bad_state(managers) -> None:
    _, target = managers
    rng = target.torch_rng("policy")
    old = rng._get_state_hex()
    for malformed in ("", "00", "zz"):
        with pytest.raises(DeterminismViolationError, match="DET_RNG_SNAPSHOT_STATE_INVALID"):
            rng._set_state_hex(malformed)
        assert rng._get_state_hex() == old


def test_mutation_stream_consumes_full_domain_seed_and_labels_legacy(monkeypatch) -> None:
    import random
    import simulation.rng_manager as rng

    monkeypatch.delenv("EIEL_STRICT_DETERMINISM", raising=False)
    monkeypatch.delenv("DEBUG_DETERMINISM", raising=False)
    original = rng._seed_for_domain
    stream = _seed_for_stream(731, "mutation")
    states = []
    for domain_word in (1, 1 << 32):
        def seed_for_domain(seed, domain, device="", word=domain_word):
            if seed == stream and domain == "py":
                return word
            return original(seed, domain, device)

        monkeypatch.setattr(rng, "_seed_for_domain", seed_for_domain)
        current = RNGManager(731)
        legacy = RNGManager(731, mutation_py_derivation=rng.MUTATION_PY_FOLDED_U32)
        assert current.mutation_py._getstate() == random.Random(domain_word).getstate()
        assert legacy.mutation_py._getstate() == random.Random(1).getstate()
        assert current.policy_py._getstate() == legacy.policy_py._getstate()
        assert current.capture_snapshot()["mutation_py_derivation"] == rng.MUTATION_PY_U64
        states.append(current.mutation_py._getstate())
        legacy.mutation_py.random()
        historic = legacy.capture_snapshot()
        del historic["mutation_py_derivation"]
        current.apply_snapshot_dict(historic)
        assert current.capture_snapshot() == legacy.capture_snapshot()
        assert current.mutation_py.random() == legacy.mutation_py.random()
    assert states[0] != states[1]


def test_unknown_seed_derivation_refused_before_restore(managers) -> None:
    source, target = managers
    before = target.capture_snapshot()
    snapshot = source.capture_snapshot()
    snapshot["mutation_py_derivation"] = "untagged"
    with pytest.raises(DeterminismViolationError, match="seed derivation"):
        target.apply_snapshot_dict(snapshot)
    assert target.capture_snapshot() == before
