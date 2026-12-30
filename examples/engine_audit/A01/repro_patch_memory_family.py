#!/usr/bin/env python3
"""Reproduce _memory_family_state_step premature timer expiry & stale state.

In patch_world.py:3272, timer is initialized to `delay` instead of
`delay + active_duration`, so active_duration_steps > 1 is truncated to 1 tick
and done_mask never fires to clear prior_cue/event_id/intensity/age/once.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "engine"))

import numpy as np

from env.gridworld_pkg.patch_world import _memory_family_state_step


def main() -> None:
    shape = (4, 4)
    cfg = types.SimpleNamespace(
        delay_steps=3,
        cue_duration_steps=1,
        active_duration_steps=4,
        period_steps=20,
        radius=0,
        intensity=0.5,
        schedule_enable=True,
        wdl_delayed_hazard_seed=42,
        seed=42,
    )
    prefix = "delayed_resource_depletion"
    env = types.SimpleNamespace(
        cfg=cfg,
        grid=np.zeros(shape, dtype=np.int8),
        rng_seed=42,
        delayed_resource_depletion_cue=np.zeros(shape, dtype=np.float32),
        delayed_resource_depletion_timer=np.full(shape, -1, dtype=np.int32),
        delayed_resource_depletion_active=np.zeros(shape, dtype=np.float32),
        delayed_resource_depletion_intensity=np.zeros(shape, dtype=np.float32),
        delayed_resource_depletion_age=np.zeros(shape, dtype=np.int32),
        delayed_resource_depletion_event_id=np.zeros(shape, dtype=np.int64),
        delayed_resource_depletion_prior_cue=np.zeros(shape, dtype=np.int8),
        delayed_resource_depletion_depleted_once=np.zeros(shape, dtype=np.int8),
    )
    trace = []
    cell = None
    for step in range(8):
        _memory_family_state_step(
            env,
            abs_step=step,
            prefix=prefix,
            delay_name="delay_steps",
            cue_duration_name="cue_duration_steps",
            active_duration_name="active_duration_steps",
            period_name="period_steps",
            radius_name="radius",
            intensity_name="intensity",
            intensity_default=0.5,
            schedule_enable_name="schedule_enable",
        )
        if cell is None:
            ys, xs = np.where(env.delayed_resource_depletion_cue > 0)
            cell = (int(ys[0]), int(xs[0]))
        y, x = cell
        trace.append(
            {
                "step": step,
                "cue": float(env.delayed_resource_depletion_cue[y, x]),
                "active": float(env.delayed_resource_depletion_active[y, x]),
                "timer": int(env.delayed_resource_depletion_timer[y, x]),
                "age": int(env.delayed_resource_depletion_age[y, x]),
                "prior_cue": int(env.delayed_resource_depletion_prior_cue[y, x]),
                "event_id_nonzero": bool(env.delayed_resource_depletion_event_id[y, x] != 0),
                "intensity": float(env.delayed_resource_depletion_intensity[y, x]),
                "cue_without_active_count_last": int(env.delayed_resource_depletion_cue_without_active_count_last),
            }
        )
    print(json.dumps({"active_duration_steps_configured": 4, "cell": list(cell), "trace": trace}, indent=2))


if __name__ == "__main__":
    main()
