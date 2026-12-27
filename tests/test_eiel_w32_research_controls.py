"""Audit opt-in W32 laws at the public control boundary and in the native reference."""
import hashlib
from pathlib import Path
import shutil
import subprocess

import pytest

from engine.campaigns.science_cuda_v2_native_world_v1 import _initial_capability_mask
from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import (
    ScienceNativeWorldRuntimeError, _NativeWorldRuntimeRowV1, _runtime_row,
)


def runtime(controls, tick=0):
    world = _NativeWorldRuntimeRowV1({"seed_bindings": {}, "control_bindings": controls})
    row = _runtime_row(world, tick)
    assert row[0] == _initial_capability_mask(tuple(controls), start_next_tick=tick)
    return row


def control(name, value, **schedule):
    return {"control_id": name, "resolved_value": value, "schedule": schedule or {"kind": "static"}}


def test_pulse_uses_default_laws_outside_window():
    assert runtime([])[0] == 127
    window = dict(kind="pulse_absolute_ticks", start_absolute_tick=3, duration_ticks=2)
    controls = [
        control("reproduction.balanced_transfer.enabled", True, **window),
        control("recombination.enabled", False, **window),
        control("inheritance.whole_copy.enabled", True, **window),
        control("environment.jungle.symmetric.enabled", True, **window),
        control("policy.random_ties.enabled", True, **window),
    ]
    assert [runtime(controls, t)[0] for t in (2, 3, 4, 5)] == [127, 1983, 1983, 127]


def test_conflicting_controls_rejected():
    with pytest.raises(ScienceNativeWorldRuntimeError, match="whole-copy"):
        runtime([control("inheritance.whole_copy.enabled", True)])
    for fee in (0, 16384):
        with pytest.raises(ScienceNativeWorldRuntimeError, match="balanced transfer"):
            runtime([control("reproduction.balanced_transfer.enabled", True),
                     control("reproduction.energy_cost", fee)])


@pytest.mark.skipif(not shutil.which("g++"), reason="requires a C++20 compiler")
def test_reference_laws_and_frozen_world_rows(tmp_path):
    source = Path(__file__).with_name("w32_reference_fixture.cpp")
    exe = tmp_path / "fixture"
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", str(source),
                    "-o", str(exe)], check=True)
    data = subprocess.check_output([str(exe)])
    size = 265472
    assert len(data) == 4 * size
    # Pre-integration CPU pilot, two origins at the initial and 5000 frontiers.
    assert [hashlib.sha256(data[i:i+size]).hexdigest()
            for i in range(0, len(data), size)] == [
        "769d85b19095675d08406de3db4eab72eb211a68c38a01c6440a08078ea1d4e5",
        "b39ac9107a4d75e2298f83524b7aa5e9bcaa343d14f81664a6fe73875b90fef4",
        "b4e702b9b941754f1dca4a371fd338476e05d27285f023c1f11e7cf8f8cc6d4a",
        "67f08a47f2c66238dd21d7671af66d99e571e3ac92deeddf796b7ca2c8ac1509",
    ]


def test_scattered_sites_match_native_fixture():
    torch = pytest.importorskip("torch")
    import engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 as runtime_module

    profile = "native-forager-32-margin-32-v1"
    world = _NativeWorldRuntimeRowV1({
        "initialization": {
            "spatial_placement_profile": "w32_uniform_sites_mt19937_v1",
            "initial_live_count": 8, "initial_population": 8,
            "exact_founder_composition": [{"founder_profile_id": profile, "count": 8}],
        },
        "seed_bindings": {"founder": 7200011},
    })
    path = Path(__file__).parents[1] / runtime_module.NATIVE_FOUNDER_REGISTRY_RELATIVE_PATH_V1
    projection = runtime_module.ScienceNativeWorldRuntimeProjectionV1(
        (world,), path, hashlib.sha256(path.read_bytes()).hexdigest(), "0" * 64
    )
    state = torch.zeros((1, 265472), dtype=torch.uint8)
    receipt = projection.apply_founders_to_state(state)
    assert "ordered_scattered_sites_sha256" in receipt
    sites = state[0, 23744:23760].view(torch.uint16).tolist()
    assert sites == [628, 579, 564, 309, 795, 530, 328, 396]
    owners = state[0, 192:2240].view(torch.uint16).tolist()
    assert [owners[i] for i in sites] == list(range(8))
    assert owners.count(65535) == 1016
