#!/usr/bin/env python3
"""A11 adversarial test suite 09: science_native_world_runtime_v1 & extra edge probes."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import (
    _runtime_row,
)

SCRATCH = Path(tempfile.mkdtemp(prefix="audit-"))
SCRATCH.mkdir(parents=True, exist_ok=True)


def main() -> int:
    results: dict[str, object] = {}

    def binding(cid: str, val: object) -> dict[str, object]:
        return {"control_id": cid, "resolved_value": val, "schedule": {"kind": "static"}}

    # 1. Hazardous native control values accepted directly by _runtime_row
    w_haz = SimpleNamespace(payload={
        "control_bindings": [
            binding("environment.resource.carrying_variation", -1),   # % 0 on GPU!
            binding("environment.resource.growth_variation", -1),     # % 0 on GPU!
            binding("environment.eed.loss_shift", -1),                # negative shift UB on GPU!
            binding("environment.resource.uptake_base", -10),         # negative uptake!
            binding("mutation.step", 0),                              # violates compact reducer >= 1!
            binding("mutation.rate", 99.0),                           # silently clamped to 65536!
            binding("reproduction.energy_threshold", 1 << 60),        # int64 mul overflow with Q16!
            binding("selection.pressure", 32767.0),
        ],
        "seed_bindings": {},
    })
    row = _runtime_row(w_haz, 0)
    results["hazardous_controls_accepted_by_runtime_row"] = {
        "row": list(row),
        "mutation_threshold_clamped_from_99_to": row[1],
        "mutation_step_0_accepted": row[2] == 0,
        "carrying_variation_neg1_div0_risk": row[4] == -1,
        "growth_variation_neg1_div0_risk": row[6] == -1,
        "resource_uptake_neg10_accepted": row[9] == -10,
        "eed_loss_shift_neg1_ub_risk": row[12] == -1,
        "repro_threshold_x_selection_overflows_i64": (row[13] * row[15]) >= (1 << 63),
    }

    # 2. mutation.rate = NaN crashes _runtime_row with ValueError
    w_nan = SimpleNamespace(payload={
        "control_bindings": [binding("mutation.rate", float("nan"))],
        "seed_bindings": {},
    })
    try:
        _runtime_row(w_nan, 0)
        nan_res = "NO_EXC"
    except Exception as e:
        nan_res = f"{type(e).__name__}: {e}"
    results["mutation_rate_nan"] = nan_res

    # 3. mutation.rate = -5.0 silently clamped to 0
    w_neg = SimpleNamespace(payload={
        "control_bindings": [binding("mutation.rate", -5.0)],
        "seed_bindings": {},
    })
    row_neg = _runtime_row(w_neg, 0)
    results["mutation_rate_neg5_clamped_to"] = row_neg[1]

    # 4. Also check workhorse scientific_control.py bool/negative/NaN rejection (positive check)
    from engine.perf.cuda_full_evolution_v2.workhorse import scientific_control as wsc
    wsc_rejects = {}
    for label, kw in [
        ("bool_mut", dict(effective_next_absolute_tick=0, resource_multiplier=1.0, mutation_rate=True)),
        ("nan_mut", dict(effective_next_absolute_tick=0, resource_multiplier=1.0, mutation_rate=float("nan"))),
        ("neg_mut", dict(effective_next_absolute_tick=0, resource_multiplier=1.0, mutation_rate=-0.1)),
        ("gt1_mut", dict(effective_next_absolute_tick=0, resource_multiplier=1.0, mutation_rate=1.1)),
        ("gt16_res", dict(effective_next_absolute_tick=0, resource_multiplier=16.1, mutation_rate=0.1)),
    ]:
        try:
            wsc.workhorse_scientific_control_contract_v1(**kw)
            wsc_rejects[label] = "ACCEPTED"
        except Exception as e:
            wsc_rejects[label] = f"REJECTED:{type(e).__name__}"
    results["workhorse_scientific_control_validation"] = wsc_rejects

    # 5. Check _value_at_tick pulse_absolute_ticks with negative duration_ticks
    from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import _value_at_tick
    # Also check unsorted segments in piecewise_constant_absolute_ticks!
    unsorted_res = _value_at_tick(
        {
            "control_id": "mutation.step",
            "resolved_value": 1,
            "schedule": {
                "kind": "piecewise_constant_absolute_ticks",
                "segments": [
                    {"start_absolute_tick": 100, "value": 5},
                    {"start_absolute_tick": 10, "value": 2},
                ],
            },
        },
        absolute_tick=50,
    )
    results["unsorted_piecewise_segments_at_tick_50"] = {
        "returned": unsorted_res,
        "expected": 2,
    }

    (SCRATCH / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
