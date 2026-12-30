"""Both island implementations compute raw neighbourhood counts locally."""

import numpy as np
import pytest


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_island_observations_divide_counts_exactly_once(tmp_path, device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device needed to execute the island kernel")
    from perf.cxxbackbone8r_generation_island import (
        patch_observation_frame_cpu,
        patch_observation_frame_cuda,
    )

    grid = np.full((3, 3), -1, np.int32)
    grid[1, 1:3] = [0, 1]
    fields = dict(
        agent_ids=np.array([0], np.int32),
        slots=np.array([0], np.int32),
        agent_pos_y=np.array([1, 1], np.int32),
        agent_pos_x=np.array([1, 2], np.int32),
        agent_grid=grid,
        food_grid=np.zeros_like(grid),
        energy_by_slot=np.ones(2, np.float32),
        health_by_slot=np.ones(2, np.float32),
    )
    for name in ("food_amount", "cover", "shelter", "scent", "waste", "movement_cost"):
        fields[f"patch_{name}"] = np.zeros_like(grid, dtype=np.float32)
    call = patch_observation_frame_cpu
    if device == "cuda":
        fields = {k: torch.as_tensor(v, device=device) for k, v in fields.items()}
        call = patch_observation_frame_cuda
    for include, expected in ((False, 1 / 8), (True, 2 / 9)):
        for normalize in (False, True):
            frame = call(
                **fields, view_radius=1, max_energy=1, start_health=1,
                patch_food_amount_max=1, patch_scent_max=1, patch_waste_max=1,
                patch_density_radius=1, patch_density_include_self=include,
                patch_density_normalize=normalize, patch_movement_cost_min=0,
                patch_movement_cost_max=1, build_directory=tmp_path / device,
            )
            assert float(frame[0, 6 * 9 + 4]) == pytest.approx(expected)
