"""Audit revised projected defaults and the frozen historical W32 reference."""
import hashlib
from pathlib import Path
import shutil
import subprocess

import pytest

from engine.campaigns.science_cuda_v2_native_world_v1 import _initial_capability_mask
from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import (
    ScienceNativeWorldRuntimeError, _NativeWorldRuntimeRowV1, _runtime_row,
)


SEEDS = dict(ecology=1, founder=2, policy=3, mutation=4, task_environment=5, initialization=6)


def runtime(controls, tick=0, seeds=None):
    world = _NativeWorldRuntimeRowV1({
        "seed_bindings": SEEDS if seeds is None else seeds, "control_bindings": controls,
    })
    row = _runtime_row(world, tick)
    assert row[0] == _initial_capability_mask(tuple(controls), start_next_tick=tick)
    return row


def control(name, value, **schedule):
    return {"control_id": name, "resolved_value": value, "schedule": schedule or {"kind": "static"}}


@pytest.mark.parametrize("role", list(SEEDS))
def test_every_runtime_seed_owner_must_be_resolved(role):
    with pytest.raises(ScienceNativeWorldRuntimeError, match=f"missing runtime seed owner {role}"):
        runtime([], seeds={k: v for k, v in SEEDS.items() if k != role})


def test_projected_seeds_distinguish_zero_intervention_and_continuation():
    with pytest.raises(ScienceNativeWorldRuntimeError, match="indexed Workhorse"):
        runtime([], seeds={})
    assert runtime([], seeds=dict.fromkeys(SEEDS, 0))[16:] == (0,) * 6
    assert runtime([], seeds=dict(SEEDS, intervention=7)) == runtime([])
    legacy = dict(SEEDS)
    legacy["task"] = legacy.pop("task_environment")
    assert runtime([], seeds=legacy) == runtime([])
    with pytest.raises(ScienceNativeWorldRuntimeError, match="conflicting seed aliases"):
        runtime([], seeds=dict(SEEDS, task=11))


def test_pulse_uses_default_laws_outside_window():
    assert runtime([])[0] == 7935
    window = dict(kind="pulse_absolute_ticks", start_absolute_tick=3, duration_ticks=2)
    controls = [
        control("reproduction.balanced_transfer.enabled", False, **window),
        control("recombination.enabled", False, **window),
        control("inheritance.whole_copy.enabled", True, **window),
        control("environment.jungle.symmetric.enabled", False, **window),
        control("policy.random_ties.enabled", False, **window),
        control("policy.compass_occupancy.enabled", False, **window),
        control("environment.random_conflicts.enabled", False, **window),
    ]
    assert [runtime(controls, t)[0] for t in (2, 3, 4, 5)] == [7935, 319, 319, 7935]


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


@pytest.mark.parametrize("name,bad", [
    ("mutation.step", 128), ("environment.eed.loss_shift", 16),
    ("environment.movement.cost", 32768), ("environment.wdl.damage", 32768),
    ("environment.jungle.damage_threshold", 256), ("environment.resource.uptake_base", 32768),
    ("environment.resource.growth_variation", -1), ("environment.resource.multiplier", 16.01),
    ("selection.pressure", 17), ("policy.random_ties.enabled", 1),
    ("unknown", False), ("selection.pressure", 1e-8), ("mutation.rate", 1e-8),
    ("environment.resource_multiplier", 1e-8),
])
def test_direct_controls_fail_before_packing(name, bad):
    with pytest.raises(ScienceNativeWorldRuntimeError):
        runtime([control(name, bad)])


@pytest.mark.parametrize("name,bad", [
    ("mutation.rate", float("nan")), ("mutation.rate", 99), ("mutation.rate", -5),
    ("environment.resource.carrying_variation", -1), ("environment.eed.loss_shift", -1),
    ("environment.resource.uptake_base", -10), ("reproduction.energy_threshold", 1 << 60),
    ("selection.pressure", 32767), ("mutation.step", 0),
])
def test_untrusted_control_table_rejects_each_a11_case(name, bad):
    with pytest.raises(ScienceNativeWorldRuntimeError):
        runtime([control(name, bad)])


@pytest.mark.parametrize("schedule", [
    dict(kind="pulse_absolute_ticks", start_absolute_tick=0, duration_ticks=-1),
    dict(kind="pulse_absolute_ticks", start_absolute_tick=True, duration_ticks=2),
    dict(kind="piecewise_constant_absolute_ticks", segments=[
        {"start_absolute_tick": 100, "value": 5}, {"start_absolute_tick": 10, "value": 2},
    ]),
    dict(kind="piecewise_constant_absolute_ticks", segments=[]),
    dict(kind="switch_absolute_tick", absolute_tick=-1),
])
def test_malformed_direct_schedules_are_rejected(schedule):
    with pytest.raises(ScienceNativeWorldRuntimeError):
        runtime([control("mutation.enabled", True, **schedule)])


def test_multiplier_aliases_cannot_overwrite_each_other():
    from engine.campaigns.science_cuda_v2_native_world_v1 import (
        _control_rows, ScienceCudaV2NativeWorldError,
    )

    a = control("environment.resource_multiplier", 0.8)
    b = control("environment.resource.multiplier", 0.5)
    assert runtime([a])[7] == 52429
    for rows in ([a, b], [b, a], [a, a]):
        with pytest.raises(ScienceNativeWorldRuntimeError, match="duplicated"):
            runtime(rows)
        digest = {"algorithm": "sha256", "hex": "a" * 64}
        with pytest.raises(ScienceCudaV2NativeWorldError, match="duplicated"):
            _control_rows([dict(row, descriptor_sha256=digest) for row in rows])


def test_clonal_founders_have_seeded_full_surface_positions_and_zero_inactive_genomes():
    torch = pytest.importorskip("torch")
    import engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 as mod

    def world(seed):
        return _NativeWorldRuntimeRowV1({
            "initialization": {
                "spatial_placement_profile": "deterministic_seeded_shuffle_v1",
                "initial_live_count": 17, "initial_population": 17,
                "exact_founder_composition": [{
                    "founder_profile_id": "native-forager-32-margin-32-v1", "count": 17,
                }],
            },
            "seed_bindings": {"founder": seed},
        })

    path = Path(__file__).parents[1] / mod.NATIVE_FOUNDER_REGISTRY_RELATIVE_PATH_V1
    projection = mod.ScienceNativeWorldRuntimeProjectionV1(
        (world(9), world(9 + 2**32), world(9)), path,
        hashlib.sha256(path.read_bytes()).hexdigest(), "0" * 64,
    )
    state = torch.zeros((3, 265472), dtype=torch.uint8)
    state[:, 32000:36096].view(torch.int64)[:, :256] = torch.arange(1, 257)
    binding = projection.apply_founders_to_state(state)
    assert "ordered_scattered_sites_sha256" in binding
    sites = state[:, 23744:24768].view(torch.int16)[:, :17].tolist()
    assert sites[0] == sites[2] and sites[0] != sites[1]
    assert all(len(set(row)) == 17 and max(row) > 255 for row in sites)
    for i, row in enumerate(sites):
        occ = state[i, 192:2240].view(torch.int16).tolist()
        assert [occ[p] for p in row] == list(range(17))
        assert occ.count(-1) == 1024 - 17
    assert state[:, :192].view(torch.int64)[:, 2].tolist() == [18] * 3
    assert not state[:, 32000:36096].view(torch.int64)[:, 17:].any()
    assert not state[:, 44288:158976].reshape(3, 224, 512)[:, :, 17:].any()
    assert not state[:, 158976:191744].view(torch.int16).reshape(3, 32, 512)[:, :, 17:].any()

    # Exercise the historical live < 256 duplicate-ID failure. The first
    # newborn reuses slot 0, while slot 17 must no longer carry founder ID 18.
    from engine.native_runtime.cuda_v2_science_capture_v1 import _agent_rows

    uid = state[0, :192].view(torch.int64)[2].item()
    state[0, 32000:36096].view(torch.int64)[0] = uid
    state[0, 36096:40192].view(torch.int64)[0] = 2
    state[0, 40192:44288].view(torch.int64)[0] = 3
    rows = _agent_rows(state[0].numpy().tobytes(), world_uid=101, tick=1)
    assert set(rows) == set(range(2, 19))
    assert rows[uid]["slot"] == 0


@pytest.mark.parametrize("entry", ["advance_and_drain_v3", "advance_and_drain_science_v1"])
def test_compact_owner_rejects_noncompact_dispatch_before_mutation(entry):
    from engine.perf.cuda_full_evolution_v2.direct_sparse_runtime import (
        CudaFullEvolutionDirectSparseOwnerV3, CudaFullEvolutionRuntimeError,
    )

    class IsolatedOwner(CudaFullEvolutionDirectSparseOwnerV3):
        def __init__(self):
            self._CudaFullEvolutionDirectSparseOwnerV3__compact_science_capture = True

        def _ensure_no_pending(self, operation):
            assert operation == "advance"

    with pytest.raises(CudaFullEvolutionRuntimeError, match="compact science is resident"):
        getattr(IsolatedOwner(), entry)(1)


def test_mt19937_corrected_range_and_explicit_replay(monkeypatch):
    from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import _scattered_sites

    np = pytest.importorskip("numpy")

    class Generator:
        def randint(self, _low, _high, *, dtype, size=None):
            # Zero is valid for 1024, but an excess low-tail draw for 1023.
            return [0, 0, 17] + [65535] * (size - 3) if size else 65535

    monkeypatch.setattr(np.random, "RandomState", lambda _seed: Generator())

    def sites(version, seed):
        return _scattered_sites(_NativeWorldRuntimeRowV1({
            "seed_bindings": {"founder": seed},
            "initialization": {"spatial_placement_profile": f"w32_uniform_sites_mt19937_v{version}"},
        }), 1024)

    replay = sites(1, 0)
    corrected = sites(2, 0)
    assert sorted(replay) == sorted(corrected) == list(range(1024))
    assert replay[-2] == 1023 and corrected[-2] == 17
    for version in (1, 2):
        with pytest.raises(ScienceNativeWorldRuntimeError, match="32-bit"):
            sites(version, 1 << 32)


def test_verified_controls_are_detached_from_mutable_client_requests():
    from engine.campaigns.science_cuda_v2_native_world_v1 import ScienceCudaV2NativeWorldV1
    from engine.perf.cuda_full_evolution_v2 import science_native_world_runtime_v1 as world

    def digest(value):
        return {"algorithm": "sha256", "hex": world._sha256(value)}

    row = control("environment.resource_multiplier", 0.8,
                  kind="pulse_absolute_ticks", start_absolute_tick=3, duration_ticks=2)
    row["descriptor_sha256"] = digest(row)
    body = {
        "schema_version": world.NATIVE_WORLD_SCHEMA_VERSION_V1,
        "semantic_inputs_sha256": digest("semantic"),
        "science_ownership_sha256": digest("owner"),
        "capability_mask_at_start": 7935,
        "world": {}, "initialization": {}, "seed_bindings": dict(SEEDS),
        "control_bindings": [row], "time": {"start_next_tick": 0},
    }
    request = dict(body, control_digest=digest(body))
    projected = ScienceCudaV2NativeWorldV1.from_dict(request)
    native = _NativeWorldRuntimeRowV1.from_dict(request)
    row["schedule"]["duration_ticks"] = 1
    request["seed_bindings"]["mutation"] = 8
    receipt = projected.to_dict()
    receipt["control_bindings"][0]["resolved_value"] = 0.5
    with pytest.raises(ScienceNativeWorldRuntimeError, match="digest"):
        _NativeWorldRuntimeRowV1.from_dict(request)
    for loaded in (native, _NativeWorldRuntimeRowV1.from_dict(projected.to_dict())):
        assert _runtime_row(loaded, 4)[19] == 4
        assert [_runtime_row(loaded, i)[7] for i in (0, 3, 4, 5)] == [65536, 52429, 52429, 65536]


@pytest.mark.parametrize("row", [None, {}, {"control_id": "mutation.step"}])
def test_malformed_direct_control_records_raise_projection_error(row):
    with pytest.raises(ScienceNativeWorldRuntimeError, match="malformed"):
        runtime([row])


@pytest.mark.parametrize("projected", [True, False])
def test_benchmark_fixture_unavailable_to_science_owners(projected):
    from engine.perf.cuda_full_evolution_v2.direct_sparse_runtime import (
        CudaFullEvolutionDirectSparseOwnerV3, CudaFullEvolutionRuntimeError,
    )

    class IsolatedOwner(CudaFullEvolutionDirectSparseOwnerV3):
        def __init__(self):
            self._CudaFullEvolutionDirectSparseOwnerV3__native_world_projection = (
                object() if projected else None
            )
            self._CudaFullEvolutionDirectSparseOwnerV3__native_control_vector = (
                None if projected else {"mutation.enabled": False}
            )

        def _ensure_no_pending(self, operation):
            assert operation == "full-capacity fixture"

    with pytest.raises(CudaFullEvolutionRuntimeError, match="science founders"):
        IsolatedOwner().force_full_capacity_benchmark_fixture_v2()


@pytest.mark.parametrize("unsupported", [
    "pre_gate_projection", "gate_intervention_modes", "focal_group",
    "candidate_attribution", "population_structure", "group_labels",
])
def test_unavailable_interface_cannot_be_hidden_in_a_projected_binding(unsupported):
    with pytest.raises(ScienceNativeWorldRuntimeError):
        runtime([control(unsupported, 1)])
    with pytest.raises(ScienceNativeWorldRuntimeError):
        runtime([{**control("mutation.step", 1), unsupported: 1}])
    with pytest.raises(ScienceNativeWorldRuntimeError):
        runtime([], seeds={**SEEDS, unsupported: 1})


def test_intervention_metadata_must_be_a_valid_seed_word():
    with pytest.raises(ScienceNativeWorldRuntimeError):
        runtime([], seeds=dict(SEEDS, intervention=True))


@pytest.mark.parametrize("digest", ["0" * 64, {}, {"algorithm": "sha256", "hex": "z" * 64},
                                    {"algorithm": "sha256", "hex": "0" * 64, "focal_group": 0}])
def test_native_rejects_malformed_control_descriptor_before_launch(digest):
    with pytest.raises(ScienceNativeWorldRuntimeError, match="descriptor digest"):
        runtime([{**control("mutation.step", 1), "descriptor_sha256": digest}])
