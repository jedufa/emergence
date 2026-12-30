#!/usr/bin/env python3
"""Reproduce static row-correlated WDL cue observation dropout.

Matches both patch_world.py:2106-2130 and wdl_native_contract.cpp:213-225.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "engine"))

import numpy as np
import types

from env.gridworld_pkg.patch_world import (
    _delayed_consequence_cue_observation_map,
    _wdl_delayed_hazard_observation_cue_map,
)


def main() -> None:
    grid = np.ones((32, 32), dtype=np.float32)
    env = types.SimpleNamespace(
        cfg=types.SimpleNamespace(
            wdl_delayed_hazard_observation_dropout_rate=0.3,
            wdl_delayed_hazard_seed=42,
            seed=42,
        ),
        patch_delayed_hazard_cue=grid,
        rng_seed=42,
    )
    obs = _wdl_delayed_hazard_observation_cue_map(env)
    row_dropped = (obs == 0.0).sum(axis=1)
    # Also check delayed_consequence helper across multiple ticks (no tick parameter)
    obs_delayed = _delayed_consequence_cue_observation_map(
        env, "patch_delayed_hazard_cue", "wdl_delayed_hazard_observation_dropout_rate"
    )
    row_dropped_delayed = (obs_delayed == 0.0).sum(axis=1)
    # Also check across 10 seeds: fraction of all-or-nothing rows
    all_or_nothing_across_seeds = []
    for seed in range(10):
        env.cfg.wdl_delayed_hazard_seed = seed
        env.cfg.seed = seed
        env.rng_seed = seed
        o = _wdl_delayed_hazard_observation_cue_map(env)
        rd = (o == 0.0).sum(axis=1)
        all_or_nothing_across_seeds.append(int(((rd == 0) | (rd == 32)).sum()))
    out = {
        "seed_42_dropout_0_3_row_drop_counts": [int(x) for x in row_dropped.tolist()],
        "seed_42_all_or_nothing_rows": int(((row_dropped == 0) | (row_dropped == 32)).sum()),
        "seed_42_total_dropped_fraction": float((obs == 0.0).mean()),
        "delayed_consequence_all_or_nothing_rows": int(
            ((row_dropped_delayed == 0) | (row_dropped_delayed == 32)).sum()
        ),
        "all_or_nothing_rows_seeds_0_to_9": all_or_nothing_across_seeds,
    }
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
