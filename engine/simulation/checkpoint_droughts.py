"""Portable spatial drought state for the Python world checkpoint.

The schedule uses a deterministic hash per region and absolute tick. Resuming
requires the realized event history, cooldowns and current maps. Open log
writers and host paths belong exclusively to the destination environment.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
from typing import Any

import numpy as np

from env.gridworld_pkg.spatial_droughts import DroughtEvent
from simulation.control_plane_pkg.util_json import canonical_json_bytes_lossless


_SCHEMA = "spatial_droughts_state_v1"


def _digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes_lossless(obj)).hexdigest()


def export_droughts(env: Any) -> dict[str, Any]:
    system = env._spatial_droughts
    if system is None or not system.enabled:
        raise ValueError("enabled drought system was not initialized")
    shape = (system.height, system.width)

    def encode(current: np.ndarray, internal: np.ndarray) -> str:
        if (
            current.shape != shape or current.dtype != np.float32
            or not np.isfinite(current).all() or not np.array_equal(current, internal)
        ):
            raise ValueError("inconsistent spatial drought maps")
        return current.astype("<f4", copy=False).tobytes().hex()

    state = {
        "schema_version": _SCHEMA,
        "width": system.width,
        "height": system.height,
        "base_seed": system.base_seed,
        "spec_sha256": _digest(system.spec),
        "schedule_mode": system.schedule_mode,
        "next_event_id": system._next_event_id,
        "events": [asdict(event) for event in system._events],
        "last_start_by_region": dict(system._last_start_by_region),
        "regrowth_f32le_hex": encode(env.drought_regrowth_mult_map, system._regrowth_map),
        "spawn_f32le_hex": encode(env.drought_spawn_mult_map, system._spawn_map),
    }
    # Keep a lossless binding even when the enclosing world hash normalizes floats.
    state["state_sha256"] = _digest(state)
    return state


def _decode_map(value: str, width: int, height: int) -> np.ndarray:
    if not isinstance(value, str) or len(value) != 8 * width * height:
        raise ValueError("invalid spatial drought map extent")
    data = np.frombuffer(bytes.fromhex(value), dtype="<f4")
    if not np.isfinite(data).all():
        raise ValueError("nonfinite spatial drought map")
    return data.reshape((height, width)).astype(np.float32, copy=True)


def decode_droughts(state: dict[str, Any]) -> tuple:
    """Check integrity and scheduler invariants without running a simulation tick."""
    if not isinstance(state, dict) or state.get("schema_version") != _SCHEMA:
        raise ValueError("invalid spatial drought schema")
    body = dict(state)
    supplied = body.pop("state_sha256", None)
    if supplied != _digest(body):
        raise ValueError("spatial drought state digest mismatch")
    width, height = state["width"], state["height"]
    mode = state["schedule_mode"]
    if (
        any(type(n) is not int or n <= 0 for n in (width, height, state["next_event_id"]))
        or type(state["base_seed"]) is not int
        or mode not in ("explicit", "stochastic")
        or not isinstance(state["events"], list)
        or not isinstance(state["last_start_by_region"], dict)
    ):
        raise ValueError("invalid spatial drought scheduler")
    events = []
    identifiers = set()
    cooldowns = {}
    previous_key = None
    for raw in state["events"]:
        event = DroughtEvent(**raw)
        integers = (
            event.event_id, event.start_step, event.peak_start, event.peak_end,
            event.end_step, event.ramp_steps, event.duration_steps, event.recovery_steps,
        )
        if (
            any(type(n) is not int for n in integers)
            or not isinstance(event.region_id, str) or not event.region_id
            or event.mode != mode
            or event.event_id in identifiers or event.event_id < 1
            or min(event.ramp_steps, event.duration_steps, event.recovery_steps) < 0
            or event.peak_start != event.start_step + event.ramp_steps
            or event.peak_end != event.peak_start + event.duration_steps
            or event.end_step != event.peak_end + event.recovery_steps
            or any(type(v) not in (int, float) or not np.isfinite(v)
                   for v in (event.target_regrowth, event.target_spawn))
        ):
            raise ValueError("invalid spatial drought event")
        key = (event.start_step, event.event_id)
        if previous_key is not None and key <= previous_key:
            raise ValueError("unsorted spatial drought events")
        previous_key = key
        identifiers.add(event.event_id)
        events.append(event)
        if mode == "stochastic":
            cooldowns[event.region_id] = event.start_step
    if state["next_event_id"] != max(identifiers, default=0) + 1:
        raise ValueError("inconsistent spatial drought event cursor")
    if (
        any(type(n) is not int for n in state["last_start_by_region"].values())
        or cooldowns != state["last_start_by_region"]
    ):
        raise ValueError("inconsistent spatial drought cooldowns")
    return (
        events,
        cooldowns,
        _decode_map(state["regrowth_f32le_hex"], width, height),
        _decode_map(state["spawn_f32le_hex"], width, height),
    )


def restore_droughts(env: Any, world: dict[str, Any]) -> None:
    if not getattr(env, "spatial_droughts_enable", False):
        if "spatial_droughts" in world:
            raise ValueError("destination has spatial droughts disabled")
        return
    if "spatial_droughts" not in world:
        raise ValueError("missing spatial drought state in enabled world")
    state = world["spatial_droughts"]
    events, cooldowns, regrowth, spawn = decode_droughts(state)
    target = env._spatial_droughts
    if (
        target is None or not target.enabled
        or (target.height, target.width) != regrowth.shape
        or regrowth.shape != env.grid.shape
        or target.base_seed != state["base_seed"]
        or target.schedule_mode != state["schedule_mode"]
        or _digest(target.spec) != state["spec_sha256"]
        or any(event.region_id not in target._regions for event in events)
    ):
        raise ValueError("spatial drought configuration mismatch")
    # Existing logs can be a subset after moving a portable checkpoint to a
    # fresh run directory. Refuse conflicting or later history in the target.
    by_id = {event.event_id: event for event in events}
    if any(by_id.get(event.event_id) != event for event in target._events):
        raise ValueError("spatial drought event history conflicts with destination")
    # Keep the original scheduler intact for transaction rollback. Its compiled
    # masks and destination log writers remain shared, and restore emits no logs.
    restored = copy.copy(target)
    restored._events = events
    restored._next_event_id = state["next_event_id"]
    restored._last_start_by_region = cooldowns
    restored._regrowth_map = regrowth
    restored._spawn_map = spawn
    env._spatial_droughts = restored
    env.drought_regrowth_mult_map = regrowth
    env.drought_spawn_mult_map = spawn
