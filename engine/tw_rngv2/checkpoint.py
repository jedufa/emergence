"""Backend-neutral V2 semantic checkpoint. No MT/tape/cache state."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from typing import Any

from .contract import (
    CONTRACT_HASH,
    CONTRACT_IDENTITY,
    NAMESPACE_DEFAULT,
    SEMANTIC_EPOCH,
    TWDMATH_IDENTITY,
)


def _canonical(document: dict[str, Any]) -> bytes:
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


@dataclass(slots=True)
class SemanticCheckpoint:
    contract_identity: str
    contract_hash: str
    twdmath_identity: str
    rng_namespace_key64: int
    semantic_epoch: int
    world_uids: tuple[int, ...]
    absolute_tick: int
    next_entity_uid: tuple[int, ...]
    pending_work: str = "none"
    config_digest: str = "0" * 64
    algorithm: str = "Philox4x32-10"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["world_uids"] = list(self.world_uids)
        payload["next_entity_uid"] = list(self.next_entity_uid)
        return payload

    def digest(self) -> str:
        return sha256(_canonical(self.to_dict())).hexdigest()


def capture_checkpoint(
    *,
    world_uids: tuple[int, ...],
    absolute_tick: int,
    next_entity_uid: tuple[int, ...],
    rng_namespace_key64: int = NAMESPACE_DEFAULT,
    semantic_epoch: int = SEMANTIC_EPOCH,
    config_digest: str = "0" * 64,
) -> SemanticCheckpoint:
    # Use the same admission checks on both sides of the wire. Converting
    # first would quietly turn a boolean or fractional cursor into another ID.
    return restore_checkpoint({
        "contract_identity": CONTRACT_IDENTITY,
        "contract_hash": CONTRACT_HASH,
        "twdmath_identity": TWDMATH_IDENTITY,
        "rng_namespace_key64": rng_namespace_key64,
        "semantic_epoch": semantic_epoch,
        "world_uids": world_uids,
        "absolute_tick": absolute_tick,
        "next_entity_uid": next_entity_uid,
        "pending_work": "none",
        "config_digest": config_digest,
        "algorithm": "Philox4x32-10",
    })


def restore_checkpoint(payload: dict[str, Any] | SemanticCheckpoint) -> SemanticCheckpoint:
    document = payload.to_dict() if isinstance(payload, SemanticCheckpoint) else payload
    if not isinstance(document, dict) or set(document) != {f.name for f in fields(SemanticCheckpoint)}:
        raise ValueError("checkpoint RNG fields differ from the semantic contract")
    if document.get("pending_work") != "none":
        raise ValueError("checkpoint pending_work must be none")
    if (
        document.get("contract_hash") != CONTRACT_HASH
        or document.get("contract_identity") != CONTRACT_IDENTITY
        or document.get("twdmath_identity") != TWDMATH_IDENTITY
        or document["algorithm"] != "Philox4x32-10"
    ):
        raise ValueError("checkpoint RNG contract identity does not match this runtime")
    for field, maximum in (
        ("rng_namespace_key64", (1 << 64) - 1),
        ("semantic_epoch", (1 << 16) - 1),
        ("absolute_tick", (1 << 48) - 1),
    ):
        value = document.get(field)
        if type(value) is not int or not 0 <= value <= maximum:
            raise ValueError(f"checkpoint {field} is out of range")
    if document["semantic_epoch"] != SEMANTIC_EPOCH:
        raise ValueError("checkpoint RNG semantic epoch does not match this runtime")
    worlds = document.get("world_uids")
    cursors = document.get("next_entity_uid")
    if not isinstance(worlds, (tuple, list)) or not isinstance(cursors, (tuple, list)) or len(worlds) != len(cursors):
        raise ValueError("checkpoint world and entity cursor rows must align")
    if not worlds:
        raise ValueError("checkpoint must contain at least one world")
    if any(type(uid) is not int or not 0 <= uid < (1 << 32) for uid in worlds) or len(set(worlds)) != len(worlds):
        raise ValueError("checkpoint world identities must be unique uint32 values")
    # One past the largest entity denotes an exhausted allocator.
    if any(type(uid) is not int or not 1 <= uid <= (1 << 48) for uid in cursors):
        raise ValueError("checkpoint next entity identities are out of range")
    config_digest = document["config_digest"]
    if not isinstance(config_digest, str) or len(config_digest) != 64 or any(
        char not in "0123456789abcdef" for char in config_digest
    ):
        raise ValueError("checkpoint config digest must be lowercase SHA-256")
    return SemanticCheckpoint(
        contract_identity=str(document["contract_identity"]),
        contract_hash=str(document["contract_hash"]),
        twdmath_identity=str(document["twdmath_identity"]),
        rng_namespace_key64=int(document["rng_namespace_key64"]),
        semantic_epoch=int(document["semantic_epoch"]),
        world_uids=tuple(int(value) for value in document["world_uids"]),
        absolute_tick=int(document["absolute_tick"]),
        next_entity_uid=tuple(int(value) for value in document["next_entity_uid"]),
        pending_work="none",
        config_digest=config_digest,
        algorithm=document["algorithm"],
    )
