from __future__ import annotations

from engine.tw_rngv2.address import EventAddress
from engine.tw_rngv2.checkpoint import capture_checkpoint, restore_checkpoint
from engine.tw_rngv2.contract import CONTRACT_HASH
from engine.tw_rngv2.oracle import PrototypeOracle
from engine.tw_rngv2.transaction import Transaction


def test_checkpoint_contains_only_semantic_fields() -> None:
    snap = capture_checkpoint(
        world_uids=(0, 1),
        absolute_tick=12,
        next_entity_uid=(4, 9),
    )
    payload = snap.to_dict()
    assert payload["contract_hash"] == CONTRACT_HASH
    assert payload["pending_work"] == "none"
    forbidden = {"mt", "tape", "gauss", "cursor", "philox_state"}
    blob = str(payload).lower()
    assert not any(word in blob for word in forbidden)
    restored = restore_checkpoint(payload)
    assert restored.digest() == snap.digest()


def test_late_failure_is_atomic_and_replay_matches() -> None:
    oracle = PrototypeOracle()
    tx = Transaction(oracle, world_uids=(0,), absolute_tick=3, next_entity_uid=(2,))
    addr = EventAddress(0, 0x0331, 2, 3, 1)
    first = tx.draw(addr)
    assert first.status.name == "RNG_OK"
    frontier = tx.abort()
    assert tx.published is None
    assert frontier.absolute_tick == 3
    again = oracle.generate(addr)
    assert again.words == first.words
    assert again.z0_bits == first.z0_bits
    assert again.accepted_ordinal == first.accepted_ordinal


def test_checkpoint_rejects_missing_invented_and_coerced_fields() -> None:
    import pytest

    valid = dict(world_uids=(4,), absolute_tick=8, next_entity_uid=(1,))
    payload = capture_checkpoint(**valid).to_dict()
    for key in payload:
        partial = payload.copy()
        del partial[key]
        with pytest.raises(ValueError):
            restore_checkpoint(partial)
    for extra in ("mt19937", "future_tape", "philox_state", "gaussian_cache"):
        with pytest.raises(ValueError):
            restore_checkpoint({**payload, extra: []})
    for key, bad in (
        ("world_uids", (True,)), ("world_uids", (1 << 32,)),
        ("absolute_tick", 8.5), ("absolute_tick", True), ("absolute_tick", 1 << 48),
        ("next_entity_uid", (0,)), ("next_entity_uid", (True,)),
        ("semantic_epoch", True), ("rng_namespace_key64", -1),
        ("config_digest", "x" * 64),
    ):
        with pytest.raises(ValueError):
            capture_checkpoint(**{**valid, key: bad})
        with pytest.raises(ValueError):
            restore_checkpoint({**payload, key: bad})
    with pytest.raises(ValueError):
        restore_checkpoint({**payload, "world_uids": [1, 1], "next_entity_uid": [1, 1]})
    with pytest.raises(ValueError):
        restore_checkpoint({**payload, "world_uids": [], "next_entity_uid": []})


def test_invalid_frontier_never_publishes_successful_draws() -> None:
    import pytest

    tx = Transaction(PrototypeOracle(), world_uids=(0,), absolute_tick=3, next_entity_uid=(2,))
    tx.draw(EventAddress(0, 0x0331, 2, 3, 1))
    tx.absolute_tick = 1 << 48
    with pytest.raises(ValueError):
        tx.commit()
    assert tx.published is None
