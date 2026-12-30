#!/usr/bin/env python3
"""Claim 4 reproduction: Unconsumed seeds, clonal shuffles, and WDL spatial blindspot bands.

Tests:
1. Real EIEL_SCIENCE_REQUEST_V1 template expansion + compilation via
   compile_science_request_v1 with replicate=[1, 2, 3, 4] (varying only
   seeds.intervention, exactly as shipped in
   _spec/campaigns/v1/eiel_science_request_v1/examples/EIEL_SCIENCE_REQUEST_V1_template_w32.json).
2. Verifies all 4 compiled worlds have distinct world IDs / intervention seeds
   yet lower to 4 bit-for-bit identical 22-element native control rows via
   science_native_world_runtime_v1._runtime_row.
3. Checks random.Random(seed_founder).shuffle(assignment) for clonal (1 profile)
   vs heterogeneous (2 profiles) founder compositions.
4. Evaluates exact WDL dropout formula from patch_world.py:2128-2129 and
   wdl_native_contract.cpp:262-267 across grid sizes and seeds to quantify
   horizontal monochromatic band fraction and tick/agent invariance.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from eiel_composition.science_request_v1_compiler import compile_science_request_v1
from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import (
    NATIVE_WORLD_CONTROL_FIELDS_V1,
    ScienceNativeWorldRuntimeProjectionV1,
    _runtime_row,
)


def wdl_dropout_mask(height: int, width: int, seed: int, dropout: float) -> np.ndarray:
    yy, xx = np.indices((height, width), dtype=np.int64)
    seed_u32 = int(seed) & 0xFFFFFFFF
    mixed = (
        yy * np.int64(1103515245)
        + xx * np.int64(12345)
        + np.int64(seed_u32)
        + np.int64(0x9E3779B9)
    ) & np.int64(0xFFFFFFFF)
    return (mixed.astype(np.float64) / float(2**32)) >= float(dropout)


def main() -> None:
    template_path = (
        REPO_ROOT
        / "_spec/campaigns/v1/eiel_science_request_v1/examples/EIEL_SCIENCE_REQUEST_V1_template_w32.json"
    )
    req = json.loads(template_path.read_text(encoding="utf-8"))
    req["dimensions"]["replicate"] = [1, 2, 3, 4]
    req["expect_worlds"] = 4

    compilation = compile_science_request_v1(req)
    bundle = compilation.world_bundle
    worlds = list(bundle.worlds)
    world_ids = [str(w.world_id) for w in worlds]
    intervention_seeds = []
    runtime_rows = []
    native_payloads = []
    for w in worlds:
        p = w.to_dict()
        sem = p["semantic_inputs"]
        seeds = dict(sem["seed_bindings"])
        intervention_seeds.append(seeds["intervention"])
        ctrl_bindings = list(sem["control_bindings"])
        native_payloads.append({"control_bindings": ctrl_bindings, "seed_bindings": seeds})

    class _RowAdapter:
        def __init__(self, payload: dict[str, object]) -> None:
            self.payload = payload

    for npayload in native_payloads:
        runtime_rows.append(_runtime_row(_RowAdapter(npayload), 0))  # type: ignore[arg-type]

    # Check clonal vs heterogeneous founder shuffle across founder seeds 1..4
    clonal_assignments = []
    hetero_assignments = []
    for s in (1, 2, 3, 4):
        c = ["native-broad-diverse-a-v1"] * 256
        random.Random(s).shuffle(c)
        clonal_assignments.append(tuple(c))
        h = ["profile-a"] * 128 + ["profile-b"] * 128
        random.Random(s).shuffle(h)
        hetero_assignments.append(tuple(h))

    # WDL dropout band quantification across 100 seeds at dropout=0.5
    wdl_stats = {}
    for size in (16, 32, 64, 128):
        total_rows = 0
        monochromatic_rows = 0
        all_kept_rows = 0
        all_dropped_rows = 0
        kept_cells = 0
        total_cells = 0
        for seed in range(100):
            mask = wdl_dropout_mask(size, size, seed, dropout=0.5)
            row_sums = mask.sum(axis=1)
            total_rows += size
            ak = int((row_sums == size).sum())
            ad = int((row_sums == 0).sum())
            all_kept_rows += ak
            all_dropped_rows += ad
            monochromatic_rows += ak + ad
            kept_cells += int(mask.sum())
            total_cells += size * size
        wdl_stats[f"{size}x{size}"] = {
            "total_rows_100_seeds": total_rows,
            "monochromatic_rows": monochromatic_rows,
            "monochromatic_fraction": monochromatic_rows / total_rows,
            "all_kept_rows": all_kept_rows,
            "all_dropped_rows": all_dropped_rows,
            "max_intra_row_delta_u32_fraction": ((size - 1) * 12345) / float(2**32),
            "overall_kept_fraction": kept_cells / total_cells,
        }

    # Check tick and agent invariance (trivially: neither is a parameter)
    mask_t0 = wdl_dropout_mask(32, 32, seed=42, dropout=0.5)
    mask_t999 = wdl_dropout_mask(32, 32, seed=42, dropout=0.5)
    assert np.array_equal(mask_t0, mask_t999)

    result = {
        "science_request_template_compilation": {
            "template_path": str(template_path.relative_to(REPO_ROOT)),
            "compiled_world_count": len(worlds),
            "distinct_world_ids": len(set(world_ids)),
            "world_ids": world_ids,
            "intervention_seeds": intervention_seeds,
            "native_control_field_count": len(NATIVE_WORLD_CONTROL_FIELDS_V1),
            "intervention_in_native_control_fields": "intervention" in NATIVE_WORLD_CONTROL_FIELDS_V1,
            "seed_founder_in_native_control_fields": "seed_founder" in NATIVE_WORLD_CONTROL_FIELDS_V1,
            "distinct_native_runtime_rows": len(set(runtime_rows)),
            "runtime_row_0": list(runtime_rows[0]),
            "all_4_runtime_rows_identical": len(set(runtime_rows)) == 1,
        },
        "founder_shuffle_test": {
            "distinct_clonal_assignments_across_seeds_1_to_4": len(set(clonal_assignments)),
            "distinct_2profile_assignments_across_seeds_1_to_4": len(set(hetero_assignments)),
        },
        "wdl_dropout_horizontal_band_stats_dropout_0_5": wdl_stats,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
