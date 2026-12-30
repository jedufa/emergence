"""Prediction only. Compile the public example without simulating any worlds."""
from collections import Counter
import json
from pathlib import Path

from eiel_composition.science_request_v1_compiler import compile_science_request_v1
from engine.campaigns.science_cuda_v2_native_world_v1 import (
    project_science_cuda_v2_native_world_v1,
)
from engine.perf.cuda_full_evolution_v2.effective_execution_v1 import _profile, _tick_key
from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import (
    ScienceNativeWorldRuntimeProjectionV1,
)


def test_paired_selection_window_has_eight_seed_sets_and_six_thresholds():
    example = (
        Path(__file__).resolve().parents[1]
        / "_spec/campaigns/v1/eiel_science_request_v1/examples"
        / "EIEL_SCIENCE_REQUEST_V1_selection_window_w32_b1024_example.json"
    )
    request = json.loads(example.read_bytes())
    bundle = compile_science_request_v1(request).world_bundle
    projection = ScienceNativeWorldRuntimeProjectionV1.from_controls([
        project_science_cuda_v2_native_world_v1(world).to_dict() for world in bundle.worlds
    ])
    levels = {0: 100, 0.125: 31, 0.25: 31, 0.5: 50, 0.75: 75, 1: 100, 1.25: 125, 1.5: 150}
    assert request["dimensions"]["pressure_intensity"] == list(levels)
    for start, end, active in ((0, 2500, 1), (2500, 10000, 2),
                               (10000, 25000, 3), (25000, None, 4)):
        assert projection.next_boundary_after(start) == end
        rows = projection.rows_at_tick(start)
        assert len(rows) == 1024
        assert len({row[16:] for row in rows}) == 8
        keys = {
            _tick_key(owner, row[owner], row[20], start)
            for row in rows for owner in (16, 18, 19)
        }
        assert len(keys) == 24
        counts = Counter()
        for row in rows:
            expected = _profile(row[:16], True)
            assert expected["effective_child_energy"] == 60
            assert expected["effective_growth_base_q16"] == 52429
            threshold = expected["effective_repro_threshold"]
            assert threshold == levels[row[15] / 65536]
            counts[threshold] += 1
        assert counts == {
            31: 64 * active, 50: 32 * active, 75: 32 * active, 100: 1024 - 192 * active,
            125: 32 * active, 150: 32 * active,
        }
