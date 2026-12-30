"""W32 run-level provenance can be checked with no CUDA device or live campaign."""

from copy import deepcopy
import json

import pytest

from eiel_composition.science_run_report import ArtifactLifecycleError, _w32_execution_evidence
from engine.campaigns.w32_execution_history_v1 import (
    W32ExecutionHistory, carry_execution_history, verified_observations,
)
from engine.perf.cuda_full_evolution_v2.effective_execution_v1 import effective_execution_v1


def _receipt(start, end, pressure=0, restored=False, seed=7, founder="a"):
    # Two matched worlds deliberately share the streams and the starting population.
    row = [7935, 2048, 1, 96, 63, 1, 3, 52429, 1, 4, 1, 24, 5, 100, 30, pressure,
           seed, 13, 23, 29, 31, 37]
    return effective_execution_v1(
        start_tick=start, end_tick=end, world_uids=(100, 101),
        rng_keys=(37, 37), capability_mask=127, control_rows=[row, row],
        founder_states=None if restored else ([founder * 64] * 2, ["b" * 64, "c" * 64]),
    )


def _result(*receipts):
    history = W32ExecutionHistory((100, 101), receipts[0]["start_next_absolute_tick"])
    for value in receipts:
        history.record(value, start=value["start_next_absolute_tick"],
                       end=value["end_next_absolute_tick"])
    return {
        "event_transport": "direct_sparse_v3",
        "next_absolute_tick": history.frontier,
        "direct_sparse_execution_receipt": {"effective_execution_v1": receipts[-1]},
        **history.result(),
    }


def _write_batch(root, result):
    path = root / "batch-0000" / "batches" / "first" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"result": result}), encoding="ascii")


def test_report_preserves_realized_controls_and_distinct_counts_across_restore(tmp_path):
    earlier = _result(_receipt(0, 64), _receipt(64, 128), _receipt(128, 137, 32768))
    later = _result(_receipt(137, 256, 32768, restored=True))
    carry_execution_history(earlier, later)
    segments = verified_observations(later)["effective_execution_segments_v1"]
    assert [len(s) for s in segments] == [2, 1]
    assert len(segments[0][0]["dispatches"]) == 2
    first = segments[0][0]["binding"]
    assert first["distinct_stream_set_count"] == first["unique_founder_state_count"] == 1
    assert first["unique_initial_state_count"] == 2
    assert segments[1][0]["binding"]["unique_initial_state_count"] is None
    profiles = [entry["binding"]["effective_profiles"][0] for entry in segments[0]]
    assert [p["effective_repro_threshold"] for p in profiles] == [100, 50]
    assert profiles[0]["effective_growth_base_q16"] == 52429
    assert profiles[0]["effective_child_energy"] == 60
    _write_batch(tmp_path, later)
    text = _w32_execution_evidence(tmp_path)
    assert '"effective_repro_threshold": 100' in text
    assert '"effective_repro_threshold": 50' in text
    assert '"unique_founder_state_count": 1' in text


@pytest.mark.parametrize("case", ["missing", "uid", "pressure", "digest", "ticks", "prefix", "final"])
def test_invalid_or_incomplete_w32_evidence_blocks_retirement(tmp_path, case):
    result = deepcopy(_result(_receipt(0, 61), _receipt(61, 110)))
    group = result["effective_execution_segments_v1"][0][0]
    if case == "missing":
        del result["effective_execution_segments_v1"]
    if case == "uid":
        group["binding"]["ordered_world_uids"].reverse()
    if case == "pressure":
        group["binding"]["effective_profiles"][0]["effective_child_energy"] += 1
    if case == "digest":
        group["dispatches"][0]["receipt_sha256"] = "0" * 64
    if case == "ticks":
        group["dispatches"][1]["start_next_absolute_tick"] += 1
    if case == "prefix":
        group["dispatches"].pop(0)
    if case == "final":
        result["next_absolute_tick"] -= 1
    _write_batch(tmp_path, result)
    with pytest.raises(ArtifactLifecycleError, match="unverified W32 batch"):
        _w32_execution_evidence(tmp_path)


def test_wrong_world_order_gaps_and_failed_retries_leave_history_intact():
    history = W32ExecutionHistory((101, 100), 0)
    with pytest.raises(ValueError, match="reordered"):
        history.record(_receipt(0, 1), start=0, end=1)
    assert history.frontier == 0 and not history.result()
    a, b = _result(_receipt(0, 1)), _result(_receipt(2, 3))
    with pytest.raises(ValueError, match="incompatible"):
        carry_execution_history(a, b)
    assert verified_observations(b)


@pytest.mark.parametrize("change", [{"seed": 11}, {"founder": "d"}, {"restored": True}])
def test_valid_receipts_cannot_rebind_an_active_segment(change):
    history = W32ExecutionHistory((100, 101), 0)
    history.record(_receipt(0, 3), start=0, end=3)
    with pytest.raises(ValueError, match="discontinuous"):
        history.record(_receipt(3, 5, **change), start=3, end=5)
    assert history.frontier == 3


@pytest.mark.parametrize("change", [{"seed": 11}, {"founder": "d"}])
def test_resealed_restore_fails_without_partial_append(change):
    prefix = _result(_receipt(0, 3))
    current = _result(_receipt(3, 5, **change))
    original = deepcopy(current)
    with pytest.raises(ValueError, match="discontinuous"):
        carry_execution_history(prefix, current)
    assert current == original
    current["effective_execution_segments_v1"][:0] = prefix["effective_execution_segments_v1"]
    current["effective_execution_start_next_tick"] = 0
    with pytest.raises(ValueError, match="discontinuous"):
        verified_observations(current)


def test_restored_state_access_cannot_reappear():
    prefix = _result(_receipt(3, 4, restored=True))
    with pytest.raises(ValueError, match="initial state"):
        carry_execution_history(prefix, _result(_receipt(4, 5)))


def test_zero_dispatch_resume_reuses_only_identical_terminal_evidence():
    previous = _result(_receipt(0, 5))
    final = dict(deepcopy(previous), committed_world_ticks=10, world_count=2)
    carry_execution_history(previous, final)
    assert previous["effective_execution_segments_v1"] == final["effective_execution_segments_v1"]
    with pytest.raises(ValueError, match="terminal"):
        carry_execution_history(previous, _result(_receipt(0, 5, seed=23)))


def test_resealed_truncated_prefix_rejected_against_committed_volume_or_plan():
    final = _result(_receipt(3, 5))
    assert verified_observations(final, expected_start=3)
    with pytest.raises(ValueError, match="prefix"):
        verified_observations(final, expected_start=0)
    with pytest.raises(ValueError, match="committed world"):
        verified_observations(dict(final, committed_world_ticks=10, world_count=2))
    carry_execution_history(_result(_receipt(0, 3)), final)
    assert verified_observations(dict(final, committed_world_ticks=10, world_count=2), expected_start=0)
