from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PERF = ROOT / "engine" / "perf"
KERNELS = PERF / "cuda_architecture_b_flattened_controller_v1_kernels.cu"
FLAT_EVENTS = PERF / "cuda_architecture_b_flattened_birth_events_v2.cuh"
PERSISTENT_EVENTS = PERF / "cuda_architecture_b_persistent_birth_events.cuh"


def test_flattened_controller_has_explicit_mate_and_asexual_routes() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    assert "mate_plan::plan_births_serial_v1" in source
    assert (
        "stage_ordinary_fixed_mlp_child_scalar_genomes_with_mates_"
        "external_scratch_v3"
    ) in source
    assert (
        "stage_ordinary_fixed_mlp_child_scalar_genomes_external_scratch_v2"
    ) in source
    assert "if (!birth_config.requires_mate)" in source
    assert (
        "if (arguments.birth_config.requires_mate && birth_capacity <= 2)"
        in source
    )
    assert "transaction_status[0] = 213;" in source


def test_mate_commit_updates_both_parent_authorities() -> None:
    source = KERNELS.read_text(encoding="utf-8")

    for required in (
        "committed_mate_agent_ids",
        "arguments.energy[mate_index]",
        "arguments.policy_energy_observation[mate_index]",
        "arguments.birth_state.repro_cooldown[mate_index]",
        "arguments.birth_state.offspring_count[mate_index] += 1",
        "cell_capacity_offset + mate_slot",
    ):
        assert required in source


def test_birth_event_contract_accepts_all_mate_planner_reasons() -> None:
    flattened = FLAT_EVENTS.read_text(encoding="utf-8")
    persistent = PERSISTENT_EVENTS.read_text(encoding="utf-8")

    for source in (flattened, persistent):
        assert "reason >= 5 && reason <= 6" in source
        assert "reason >= 7 && reason <= 12" in source

    for path in (KERNELS, PERF / "cuda_architecture_b_flattened_wdl_controller_v2_kernels.cu"):
        source = path.read_text(encoding="utf-8")
        assert source.count("flattened_birth_events_v2::emits_failed_birth_event_v2(reason)") == 3
        assert source.count("flattened_birth_events_v2::is_non_event_reason_v2(") == 2


def test_birth_event_reservation_and_capacity_for_both_planners(tmp_path: Path) -> None:
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("host C++ compiler required")
    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n#define __device__\n#define __host__\n#define __forceinline__ inline\n",
        encoding="ascii",
    )
    source = tmp_path / "birth_events.cpp"
    source.write_text(
        r"""
#include "cuda_architecture_b_flattened_birth_events_v2.cuh"
#include <cassert>
#include <initializer_list>
namespace events = eiel::cuda_architecture_b::flattened_birth_events_v2;

int main() {
    for (int reason = -1; reason <= 13; ++reason) {
        const bool event = reason == 1 || reason == 2 || reason == 3
            || reason == 5 || reason == 6;
        assert(events::emits_failed_birth_event_v2(reason) == event);
        for (bool mate : {false, true}) {
            const bool valid = reason > 0 && reason <= (mate ? 12 : 9);
            assert(events::is_non_event_reason_v2(reason, mate) == (valid && !event));
        }
    }
    const int64_t ids[] = {99};
    const int32_t lineage[] = {0};
    const int64_t slots[] = {0, 0, 0, 0};
    const int32_t reasons[] = {4, 5, 6, 12};
    for (int count : {3, 4}) {
        for (int capacity : {1, 2}) {
            int32_t status = -1;
            int64_t rows = -1;
            events::preflight_ordinary_birth_events_external_scratch_v2(
                {ids, lineage, lineage, 1}, {slots, reasons, count, 4}, {},
                {0, capacity, 0}, status, rows
            );
            assert(rows == 2);
            assert(status == (capacity == 1 ? events::kStatusCapacityExceeded : events::kStatusOk));
        }
    }
}
""",
        encoding="ascii",
    )
    binary = tmp_path / "birth_events"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(tmp_path), "-I", str(PERF), str(source), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
