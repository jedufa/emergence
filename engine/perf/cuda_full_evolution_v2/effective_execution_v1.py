"""Reconstruct the applied W32 development laws from a sealed dispatch readback.

Only the first tick's generated keys are counted. The stream bundles are
stable across dispatch boundaries. Neither count implies independent outcomes.
Growth is a base before site variation, terrain, rounding, waste and capacity.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from typing import Any

from .layout import state_layout_v2
from .runtime import FULL_CAPABILITY_MASK_V2, RNG_SEMANTIC_EPOCH_V4
from .science_native_world_runtime_v1 import _splitmix64


_SCHEMA = "eiel_cuda_v2_effective_execution_v1"
_SCALAR = (2048, 1, 96, 63, 1, 3, 65536, 1, 4, 1, 24, 5, 100, 30, 65536)
_LIMITS = (8191, 65536, 127, 65535, 65535, 65535, 65535, 16 << 16,
           32767, 32767, 32767, 255, 15, 32767, 16383, 16 << 16)
_MAX_I64 = (1 << 63) - 1


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("ascii")).hexdigest()


def initial_states_v1(state: Any) -> tuple[list[str], list[str]]:
    """One bounded read of actual initial state. Never count the carrier header."""
    layout = state_layout_v2()
    agents = layout.field("position").offset_bytes
    sites = layout.field("occupancy").offset_bytes
    end = layout.canonical_checkpoint_bytes_per_world
    if state.dim() != 2 or state.size(1) != layout.state_bytes_per_world:
        raise ValueError("unexpected W32 receipt state layout")
    founder, physical = [], []
    for offset in range(0, state.size(0), 8):
        # Contiguous, whole rows avoid a hidden device-side packing allocation.
        host = state[offset:offset + 8].detach().cpu().numpy()
        for row in host:
            raw = memoryview(row).cast("B")
            founder.append(hashlib.sha256(raw[agents:end]).hexdigest())
            physical.append(hashlib.sha256(raw[sites:end]).hexdigest())
    return founder, physical


def _integer(value: object, minimum: int = 0, maximum: int = _MAX_I64) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _profile(words: tuple[int, ...], projected: bool) -> dict[str, Any]:
    if len(words) != 16 or any(
        not _integer(n, int(i in (2, 13, 14)), limit)
        for i, (n, limit) in enumerate(zip(words, _LIMITS, strict=True))
    ) or ((words[0] & 256) and (words[0] & 64)):
        raise ValueError("invalid W32 effective control words")
    pressure, nominal, cost = words[15], words[13], words[14]
    threshold = (nominal * pressure >> 16) if pressure else nominal
    growth = min(65535 << 16, words[5] * words[7])
    return {
        "scope": "projected" if projected else "scalar",
        "control_words": list(words),
        "effective_repro_threshold": min(32767, max(cost + 1, threshold)),
        "effective_child_energy": 2 * cost if not projected or words[0] & 128 else 80,
        "effective_growth_base_q16": growth,
        "effective_growth_floor": growth >> 16,
        "effective_growth_remainder_q16": growth & 65535,
    }


def _tick_key(owner: int, seed: int, stream: int, tick: int) -> int:
    tag = (RNG_SEMANTIC_EPOCH_V4 << 32) | owner
    root = _splitmix64(seed ^ _splitmix64(tag))
    return _splitmix64(tick ^ _splitmix64(stream ^ root))


def effective_execution_v1(
    *,
    start_tick: int,
    end_tick: int,
    world_uids: Sequence[int],
    rng_keys: Sequence[int],
    capability_mask: int,
    control_rows: Sequence[Sequence[int]] | None = None,
    founder_states: tuple[Sequence[str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Bind the compiled scalar defaults or applied projected int64 words."""
    count = len(world_uids)
    projected = control_rows is not None
    if (not count or not _integer(start_tick) or not _integer(end_tick)
            or start_tick >= end_tick or len(rng_keys) != count
            or not _integer(capability_mask, 0, FULL_CAPABILITY_MASK_V2)
            or not all(_integer(uid, 1) for uid in world_uids)
            or len(set(world_uids)) != count or not all(_integer(seed) for seed in rng_keys)
            or (projected and (len(control_rows) != count or capability_mask != FULL_CAPABILITY_MASK_V2))):
        raise ValueError("invalid W32 effective execution identity")
    indices: dict[tuple[int, ...], int] = {}
    profiles, assignments, streams, seeds = [], [], [], []
    generated = set()
    for i, uid in enumerate(world_uids):
        if control_rows is None:
            words = (capability_mask, *_SCALAR)
            bundle = ((0, rng_keys[i], uid),)
        else:
            row = tuple(control_rows[i])
            if len(row) != 22 or not all(_integer(n) for n in row) or row[21] != rng_keys[i]:
                raise ValueError("invalid W32 applied seed words")
            words = row[:16]
            seeds.append(list(row[16:]))
            # Three keys are generated before branching on any active capability.
            bundle = tuple((owner, row[owner], row[20]) for owner in (16, 18, 19))
        if words not in indices:
            indices[words] = len(profiles)
            profiles.append(_profile(words, projected))
        assignments.append(indices[words])
        streams.append(_digest(bundle))
        generated.update(_tick_key(*parts, start_tick) for parts in bundle)
    if start_tick == 0 and founder_states is None:
        raise ValueError("initial W32 dispatch requires observed founder states")
    founders = physical = None
    if founder_states is not None:
        founders, physical = (list(vector) for vector in founder_states)
        for vector in (founders, physical):
            if len(vector) != count or any(
                type(d) is not str or len(d) != 64 or any(c not in "0123456789abcdef" for c in d)
                for d in vector
            ):
                raise ValueError("invalid W32 initial state identity")
    body = {
        "schema_version": _SCHEMA,
        "start_next_absolute_tick": start_tick,
        "end_next_absolute_tick": end_tick,
        "world_count": count,
        "ordered_world_uids": list(world_uids),
        "rng_semantic_epoch": RNG_SEMANTIC_EPOCH_V4,
        "ordered_rng_keys": list(rng_keys),
        "ordered_seed_words": seeds if projected else None,
        "scalar_capability_mask": capability_mask,
        "effective_profiles": profiles,
        "ordered_profile_indices": assignments,
        "ordered_stream_set_sha256": streams,
        "distinct_stream_set_count": len(set(streams)),
        "distinct_executed_rng_key_count": len(generated),
        "rng_key_count_tick": start_tick,
        "ordered_founder_state_sha256": founders,
        "unique_founder_state_count": None if founders is None else len(set(founders)),
        "ordered_initial_state_sha256": physical,
        "unique_initial_state_count": None if physical is None else len(set(physical)),
        "state_identity_source": "prior_checkpoint_initial_state_unavailable"
        if founders is None else "canonical_device_initialization",
        "control_readback_bytes": count * 22 * 8 if projected else 0,
    }
    return {**body, "receipt_sha256": _digest(body)}


def validate_effective_execution_v1(
    value: Mapping[str, Any], *, world_count: int, start_tick: int, end_tick: int
) -> dict[str, Any]:
    """Recompute every profile, assignment, cardinality and seal from the receipt."""
    if not isinstance(value, Mapping) or not _integer(world_count, 1):
        raise ValueError("invalid W32 effective execution receipt")
    try:
        if len(value["ordered_world_uids"]) != world_count:
            raise ValueError("W32 effective world count mismatch")
        seeds = value["ordered_seed_words"]
        profiles = value["effective_profiles"]
        rows = None if seeds is None else [
            profiles[n]["control_words"] + seed_row
            for n, seed_row in zip(value["ordered_profile_indices"], seeds, strict=True)
        ]
        founders = value["ordered_founder_state_sha256"]
        initial = value["ordered_initial_state_sha256"]
        expected = effective_execution_v1(
            start_tick=start_tick, end_tick=end_tick,
            world_uids=value["ordered_world_uids"], rng_keys=value["ordered_rng_keys"],
            capability_mask=value["scalar_capability_mask"], control_rows=rows,
            founder_states=None if founders is None and initial is None else (founders, initial),
        )
        if dict(value) != expected or _digest(dict(value)) != _digest(expected):
            raise ValueError("W32 receipt failed recomputation")
    except (IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"W32 effective execution receipt is invalid: {exc}") from exc
    return expected
