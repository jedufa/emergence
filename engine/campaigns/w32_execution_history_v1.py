"""Lossless ordered W32 dispatch observations for a campaign batch.

The per-world settings are stored once per change. The remaining fields and
digest for each temporal dispatch allow reconstruction of each owner receipt.
An interrupted batch can have several segments separated by owner restores.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from .canonical import canonical_sha256

_TICK_FIELDS = (
    "start_next_absolute_tick", "end_next_absolute_tick",
    "rng_key_count_tick", "distinct_executed_rng_key_count", "receipt_sha256",
)
_HISTORY = "effective_execution_segments_v1"
_FIRST = "effective_execution_start_next_tick"
_FIXED = ("ordered_world_uids", "ordered_rng_keys", "ordered_seed_words",
          "ordered_stream_set_sha256", "scalar_capability_mask")


def _check_successor(old, new, *, restored):
    # Schedules can vary controls. They cannot change the resident worlds,
    # reassign seed owners or introduce a new initial-state observation.
    if any(old[key] != new[key] for key in _FIXED):
        raise ValueError("discontinuous W32 world or random stream identity")
    for key in ("ordered_founder_state_sha256", "ordered_initial_state_sha256"):
        if old[key] != new[key] and not (restored and new[key] is None):
            raise ValueError("discontinuous W32 initial state identity")


def _validated(value, world_count, start, end):
    from .cuda_full_evolution_v2_perf_surface import direct_sparse_runtime_v2

    return direct_sparse_runtime_v2.validate_effective_execution_v1(
        value, world_count=world_count, start_tick=start, end_tick=end,
    )


class W32ExecutionHistory:
    """Collect execution observations, with no simulator state dependency."""

    def __init__(self, uids: Sequence[int], start_tick: int):
        self.uids = tuple(uids)
        self.frontier = self.first = start_tick
        self.ranges: list[dict[str, Any]] = []

    def record(self, value: object, *, start: int, end: int) -> None:
        if start != self.frontier:
            raise ValueError("non-contiguous W32 execution evidence")
        validated = _validated(value, len(self.uids), start, end)
        if tuple(validated["ordered_world_uids"]) != self.uids:
            raise ValueError("W32 execution evidence reordered the resident worlds")
        dispatch = {key: validated.pop(key) for key in _TICK_FIELDS}
        if not self.ranges or self.ranges[-1]["binding"] != validated:
            if self.ranges:
                _check_successor(self.ranges[-1]["binding"], validated, restored=False)
            self.ranges.append({"binding": validated, "dispatches": []})
        self.ranges[-1]["dispatches"].append(dispatch)
        self.frontier = end

    def result(self) -> dict[str, Any]:
        if not self.ranges:
            return {}
        return {_HISTORY: [self.ranges], _FIRST: self.first}


def verified_observations(
    result: Mapping[str, Any], *, expected_start: int | None = None,
) -> dict[str, Any] | None:
    """Independently verify and project a batch before retiring its manifest."""
    receipt = result.get("direct_sparse_execution_receipt")
    segments = result.get(_HISTORY)
    if segments is None and result.get("event_transport") != "direct_sparse_v3" and not (
        isinstance(receipt, Mapping) and receipt.get("schema_version")
        == "eiel_full_evolution_cuda_direct_sparse_execution_receipt_v3"
    ):
        return None
    if not isinstance(segments, list) or not segments:
        raise ValueError("missing W32 execution evidence")
    if expected_start is not None and (
        type(expected_start) is not int or expected_start != result.get(_FIRST)
    ):
        raise ValueError("W32 execution prefix disagrees with the campaign")
    last = None
    for segment in segments:
        if not isinstance(segment, list) or not segment:
            raise ValueError("missing W32 execution range")
        for index, group in enumerate(segment):
            if not isinstance(group, Mapping) or set(group) != {"binding", "dispatches"}:
                raise ValueError("invalid W32 execution range")
            common, rows = group["binding"], group["dispatches"]
            if (not isinstance(common, Mapping) or set(common).intersection(_TICK_FIELDS)
                    or not isinstance(rows, list) or not rows):
                raise ValueError("invalid W32 execution group")
            for position, row in enumerate(rows):
                if not isinstance(row, Mapping) or set(row) != set(_TICK_FIELDS):
                    raise ValueError("invalid W32 dispatch")
                start = row["start_next_absolute_tick"]
                if last is None and (type(result.get(_FIRST)) is not int or result[_FIRST] != start):
                    raise ValueError("missing W32 execution prefix")
                if last is not None and (
                    start != last["end_next_absolute_tick"]
                    or common.get("ordered_world_uids") != last["ordered_world_uids"]
                ):
                    raise ValueError("discontinuous W32 execution history")
                checked = _validated({**common, **row}, common.get("world_count"), start,
                                     row["end_next_absolute_tick"])
                if last is not None and position == 0:
                    _check_successor(last, checked, restored=index == 0)
                last = checked
    if (not isinstance(receipt, Mapping) or last is None
            or type(result.get("next_absolute_tick")) is not int
            or result.get("next_absolute_tick") != last["end_next_absolute_tick"]
            or canonical_sha256(receipt.get("effective_execution_v1")) != canonical_sha256(last)):
        raise ValueError("W32 final receipt does not match the execution history")
    if "committed_world_ticks" in result or "world_count" in result:
        if (type(result.get("world_count")) is not int
                or result["world_count"] != last["world_count"]
                or type(result.get("committed_world_ticks")) is not int
                or result["committed_world_ticks"] != last["world_count"] * (
                    result["next_absolute_tick"] - result[_FIRST]
                )):
            raise ValueError("W32 execution history does not cover the committed world ticks")
    return {_HISTORY: segments, "history_sha256": canonical_sha256(segments)}


def carry_execution_history(previous: object, current: dict[str, Any]) -> None:
    """Keep the original founder binding when a deliberate restore advances."""
    if not isinstance(previous, Mapping) or _HISTORY not in previous:
        return
    if _HISTORY not in current:
        raise ValueError("resumed W32 batch lost its execution observations")
    earlier = previous[_HISTORY]
    later = current[_HISTORY]
    if previous.get("next_absolute_tick") == current.get("next_absolute_tick"):
        # A terminal checkpoint needs no new dispatch. Only an authenticated
        # exact copy of the complete prior evidence can be reused.
        if verified_observations(previous) != verified_observations(current):
            raise ValueError("incompatible terminal W32 restore evidence")
        return
    verified_observations(previous)
    if type(current.get(_FIRST)) is not int or previous.get("next_absolute_tick") != current[_FIRST]:
        raise ValueError("incompatible W32 restore evidence")
    if not isinstance(later, list) or not later:
        raise ValueError("missing W32 restore evidence")
    combined = {**current, _HISTORY: deepcopy(earlier) + later, _FIRST: previous[_FIRST]}
    verified_observations(combined)
    current[_HISTORY] = combined[_HISTORY]
    current[_FIRST] = previous[_FIRST]
