#!/usr/bin/env python3
"""A04 repro 06: CPU-native WDL+Jungle project adapter silently zeros WDL metrics.

engine/campaigns/production_engine_native_bindings.py:
- wdl_jungle_fixed_mlp_cpu_native_adapters_v1() reuses _patch_fixed_cpu_project_adapter
- _patch_fixed_cpu_project_adapter hardcodes:
    "wdl.lethal_exposure_total": 0,
    "wdl.damage_total": 0.0,
- Meanwhile, _project_native_cell_metrics_v1 (used by GPU WDL/WDL+Jungle adapters)
  aggregates actual lethal_exposure_count and damage_total from WDL metrics tensors.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.campaigns import production_engine_native_bindings as bindings


def main() -> None:
    cpu_adapters = bindings.wdl_jungle_fixed_mlp_cpu_native_adapters_v1()
    proj_fn = cpu_adapters["projector"]
    assert proj_fn is bindings._patch_fixed_cpu_project_adapter

    # Simulate a completed WDL+Jungle generation with real WDL exposure/damage
    # present in the raw generation result and checkpoint projection.
    projection = {
        "metadata": {"generation": 1, "tick": 0},
        "tensors": {"alive_mask": torch.tensor([True, True, False], dtype=torch.bool)},
    }
    prepared = bindings.PreparedNativeMechanicsOwnerV1(
        physical_window_arguments=SimpleNamespace(),
        source_projections=(projection,),
        cell_ids=("wdl-cell-0",),
    )
    direct_result = {
        "completed_generations": 1,
        "terminal_generation": 1,
        "checkpoint_projections": (projection,),
        "cpu_generation_results": (
            {
                "generation_index": 0,
                "alive_count": 2,
                "committed_birth_rows": 1,
                "death_rows": 1,
                "wdl_lethal_exposure_count": 7,
                "wdl_damage_total": 12.5,
            },
        ),
    }
    settlement = proj_fn(prepared, direct_result=direct_result, reporting_enabled=True)
    row = settlement.compact_result_rows[0]

    # Compare with GPU metric projector behavior on the exact same semantic counts
    gpu_summary = torch.zeros((1, 1, 31), dtype=torch.float64)
    gpu_summary[0, 0, 0] = 0.0  # generation
    gpu_summary[0, 0, 4] = 2.0  # alive_after_turnover
    gpu_summary[0, 0, 6] = 1.0  # births
    wdl_metrics = torch.zeros((1, 1, 19), dtype=torch.float64)
    wdl_metrics[0, 0, 10] = 7.0   # lethal_exposure_count
    wdl_metrics[0, 0, 17] = 12.5  # damage_total
    gpu_row = bindings._project_native_cell_metrics_v1(
        (projection,),
        cell_ids=("wdl-cell-0",),
        direct_result={
            "generation_summary_scalar": gpu_summary,
            "completed_generations": 1,
        },
        wdl_generation_metrics=wdl_metrics,
    )[0]

    result = {
        "cpu_projector_is_patch_projector": proj_fn is bindings._patch_fixed_cpu_project_adapter,
        "cpu_metrics": row["metrics"],
        "cpu_generation_metrics": row["generation_metrics"],
        "gpu_metrics": gpu_row["metrics"],
        "gpu_generation_metrics": gpu_row["generation_metrics"],
        "cpu_emits_population_deaths": "population.deaths" in row["metrics"],
        "gpu_emits_population_deaths": "population.deaths" in gpu_row["metrics"],
        "cpu_emits_per_gen_wdl": "wdl" in row["generation_metrics"][0],
        "gpu_emits_per_gen_wdl": "wdl" in gpu_row["generation_metrics"][0],
        "cpu_wdl_lethal_hardcoded_zero": row["metrics"]["wdl.lethal_exposure_total"] == 0,
        "cpu_wdl_damage_hardcoded_zero": row["metrics"]["wdl.damage_total"] == 0.0,
        "cpu_execute_adapter_checks_wdl_metrics": (
            "wdl" in inspect.getsource(bindings._patch_fixed_cpu_execute_adapter).lower()
            and "damage" in inspect.getsource(bindings._patch_fixed_cpu_execute_adapter).lower()
        ),
    }
    print(json.dumps(result, indent=2))
    out_path = Path(__file__).with_name("repro_06_output.json")
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
