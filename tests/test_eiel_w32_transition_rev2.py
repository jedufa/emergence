"""Portable transition oracle and a physical CUDA comparison for W32 revision 2."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from engine.perf.cuda_full_evolution_v2 import native_loader


@pytest.fixture(scope="module")
def expected_row(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("the serial transition oracle needs a C++20 compiler")
    exe = tmp_path_factory.mktemp("w32-transition") / "transition"
    source = Path(__file__).with_name("w32_transition_rev2.cpp")
    subprocess.run(
        [compiler, "-std=c++20", "-fno-strict-aliasing", "-O1", source, "-o", exe],
        check=True,
    )
    return subprocess.check_output([exe])


def test_serial_transition_and_eight_tick_snapshot(expected_row: bytes) -> None:
    from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import projected_seed_tags_v2

    assert len(expected_row) == 265472
    row = [0] * 16 + [7, 13, 23, 29, 31, 37]
    assert struct.unpack_from("<QQ", expected_row, 8 * 22) == projected_seed_tags_v2(row)
    assert projected_seed_tags_v2(row) != projected_seed_tags_v2(None)
    assert hashlib.sha256(expected_row).hexdigest() == (
        "3ed6f05452779d83ea77ea3de21a8d600b96b93056dd9daae965526755749f34"
    )


def test_frozen_sources_are_separate_from_production() -> None:
    native = Path(native_loader.__file__).parent / "native"
    for name, digest in {
        "full_evolution_v2.cu": "cfada1c0c3b97a66be37ed16de445bc6f12626b4aed8c5979df7031628ce46a3",
        "serial_host_v1.hpp": "7d96b005c00d09ccf03cad7fe247ed2f084d06f3db4b485d885050554eaf3fd7",
    }.items():
        assert hashlib.sha256((native / name).read_bytes()).hexdigest() == digest
    for inventory in (
        native_loader.BOUND_SOURCE_RELATIVE_PATHS_V2,
        native_loader.NATIVE_ARTIFACT_LIVE_DEPENDENCY_PATHS_V2,
    ):
        names = {Path(p).name for p in inventory}
        assert {"full_evolution_v2_rev2.cu", "tensor_regions_v2.hpp"} <= names
        assert "full_evolution_v2.cu" not in names


def test_transition_addendum_governs_current_executable_only() -> None:
    from engine.perf.cuda_full_evolution_v2 import runtime
    from engine.perf.cuda_full_evolution_v2 import science_native_world_runtime_v1 as world

    path = native_loader.TRANSITION_ADDENDUM_PATH_V2
    assert path in native_loader.NORMATIVE_EXECUTION_CONTRACT_PATHS_V2
    assert path in native_loader.BOUND_SOURCE_RELATIVE_PATHS_V2
    assert path in native_loader.NATIVE_ARTIFACT_LIVE_DEPENDENCY_PATHS_V2
    spec = json.loads((native_loader.PROJECT_ROOT / path).read_bytes())
    assert spec["extension_version"] == native_loader.EXTENSION_VERSION_V2
    assert spec["projected_world_schema"] == world.NATIVE_WORLD_SCHEMA_VERSION_V1
    assert spec["rng"]["semantic_epoch"] == runtime.RNG_SEMANTIC_EPOCH_V4
    assert list(spec["rng"]["projected_owners"]) == list(world.NATIVE_WORLD_CONTROL_FIELDS_V1[16:])
    bits = {field: 1 << bit for field, bit in spec["projected_capability_bits"].items()}
    assert bits == world._CAPABILITY_BITS
    assert sum(bit for field, bit in bits.items() if world._DEFAULTS[field]) == (
        spec["projected_default_mask"]
    )


def test_resealed_legacy_manifest_refused_before_import(tmp_path: Path) -> None:
    artifact = tmp_path / "legacy.so"
    manifest = artifact.with_suffix(".so.manifest.json")
    body = {
        "schema_version": native_loader.BUILD_MANIFEST_SCHEMA_V2,
        "immutable_output": True,
        "prebuilt_outside_hot_advance": True,
        "runtime_jit": False,
        "compiled_from_sealed_snapshot": True,
        "sealed_snapshot": {
            "files_mode": "0444",
            "directories_mode": "0555",
            "post_compile_inventory_verified": True,
        },
        "profile": native_loader.CUDA_NATIVE_PROFILE_V2,
        "route_id": native_loader.CUDA_NATIVE_ROUTE_V2,
        "native_abi": native_loader.CUDA_NATIVE_ABI_V1,
        "extension_version": "eiel_full_evolution_cuda_native_extension_v2",
    }
    body["manifest_sha256"] = native_loader.canonical_sha256(body)
    artifact.write_bytes(b"legacy")
    manifest.write_text(json.dumps(body), encoding="utf-8")
    artifact.chmod(0o444)
    manifest.chmod(0o444)
    with pytest.raises(native_loader.CudaFullEvolutionNativeLoadError, match="extension version"):
        native_loader.validate_prebuilt_cuda_full_evolution_v2(artifact)


def test_science_transition_on_device(expected_row: bytes) -> None:
    prebuilt = os.getenv("EIEL_FULL_EVOLUTION_CUDA_V2_PREBUILT")
    if not prebuilt:
        pytest.skip("requires a revision 2 CUDA prebuilt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a physical CUDA device")
    module = native_loader.load_prebuilt_cuda_full_evolution_v2(Path(prebuilt)).module
    state = torch.empty((1, len(expected_row)), dtype=torch.uint8, device="cuda")
    uids = torch.tensor([71], dtype=torch.int64, device="cuda")
    controls = torch.tensor(
        [[7935, 2048, 1, 96, 63, 1, 3, 52429, 1, 4, 1, 24, 5, 100, 30, 0,
          7, 13, 23, 29, 31, 37]], device="cuda", dtype=torch.int64,
    )
    module.initialize_science_worlds_v1(state, uids, controls, 0)
    events = torch.empty((1, 8192, 32), dtype=torch.uint8, device="cuda")
    counts = torch.zeros(1, dtype=torch.int32, device="cuda")
    validation = torch.zeros_like(counts)
    with pytest.raises(RuntimeError, match="overlap"):
        module.advance_direct_sparse_worlds_v1(state, events, counts, counts, controls, 8, 8192)
    with pytest.raises(RuntimeError, match="overlap"):
        module.initialize_science_worlds_v1(state, state.view(torch.int64)[0, :1], controls, 0)
    module.advance_direct_sparse_worlds_v1(state, events, counts, validation, controls, 8, 8192)
    assert validation.item() == 0
    assert state.cpu().numpy().tobytes() == expected_row
    legacy = state.clone()
    legacy.view(torch.int64)[0, 14] = 3
    module.advance_direct_sparse_worlds_v1(legacy, events, counts, validation, controls, 1, 8192)
    assert legacy.view(torch.int64)[0, 4].item() == 9
    assert legacy.view(torch.int64)[0, 1].item() == 8
    changed = controls.clone()
    changed[0, 19] += 1
    mismatched_state = state.clone()
    module.advance_direct_sparse_worlds_v1(mismatched_state, events, counts, validation, changed, 1, 8192)
    assert mismatched_state.view(torch.int64)[0, 4].item() == 9
    assert mismatched_state.view(torch.int64)[0, 1].item() == 8
    invalid = controls.clone()
    invalid[0, 19] = -1
    rejected = state.clone()
    counts.fill_(123)
    module.advance_direct_sparse_worlds_v1(rejected, events, counts, validation, invalid, 1, 8192)
    assert rejected.view(torch.int64)[0, 4].item() == 8
    assert rejected.view(torch.int64)[0, 1].item() == 8 and counts.item() == 0
    controls[0, 2] = 0
    module.advance_direct_sparse_worlds_v1(state, events, counts, validation, controls, 1, 8192)
    header = state.view(torch.int64)
    assert header[0, 4].item() == 8
    assert header[0, 1].item() == 8
