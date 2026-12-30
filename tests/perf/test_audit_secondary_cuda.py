"""Execute real GPU paths using tiny public synthetic states and fresh builds."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
ROOT = Path(__file__).resolve().parents[2]


def test_pinned_slab_faults_drain_and_reuse(tmp_path: Path) -> None:
    from torch.utils.cpp_extension import load

    # Compile only the production copy owner, using the same two public C++
    # methods as the full service extension. No native service is involved.
    binding = tmp_path / "slab.cpp"
    binding.write_text(
        """
        #include "acs_native_streamed_checkpoint_v1.hpp"
        namespace acs = eiel::native::acs_native_streamed_checkpoint_v1;
        PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
            pybind11::class_<acs::SlabPool>(module, "Pool", pybind11::module_local())
                .def(pybind11::init<std::int64_t, bool>())
                .def("copy", &acs::SlabPool::copy_tensor_chunks);
        }
        """,
        encoding="utf-8",
    )
    native = ROOT / "engine/native_runtime/native"
    module = load(
        name="eiel_audit_acs_slab",
        sources=[str(binding), str(native / "acs_native_streamed_checkpoint_v1.cpp")],
        extra_include_paths=[str(native)],
        extra_cflags=["-O0"],
        build_directory=str(tmp_path),
        with_cuda=False,
    )
    pool = module.Pool(4093, True)
    work, alternate = torch.cuda.Stream(), torch.cuda.Stream()

    class FailedWrite:
        def write(self, data):
            raise OSError("audit write failure")

    class SwitchedStream:
        def write(self, data):
            torch.cuda.set_stream(alternate)
            return len(data)

    with torch.cuda.stream(work):
        source = torch.arange(16384, device="cuda").bfloat16().view(128, 128).t()
        expected = source.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        for sink, failure, text in (
            (FailedWrite(), OSError, "audit write failure"),
            (SwitchedStream(), RuntimeError, "stream changed"),
        ):
            try:
                with pytest.raises(failure, match=text):
                    pool.copy(source, sink)
                assert work.query()
            finally:
                torch.cuda.set_stream(work)
            out = io.BytesIO()
            assert pool.copy(source, out) == (len(expected) + 4092) // 4093
            assert out.getvalue() == expected


def test_c4_identity_counts_and_scalar_bounds(tmp_path: Path) -> None:
    from engine.tensor_world.c4_native import load_tensor_world_c4_identity_extension

    module = load_tensor_world_c4_identity_extension(build_directory=tmp_path)
    # First world reserves a birth, second has an invalid plan count.
    def rows(values, dtype):
        return torch.tensor([values, values], device="cuda", dtype=dtype)

    inputs = [
        rows([1, -1], torch.int64), rows([True, False], torch.bool),
        rows([[1, -1]], torch.int32), rows([4, 0], torch.float32),
        rows([1, 0], torch.float32), rows([0, 0], torch.int32),
        rows([1, 0], torch.float32), rows([4, 0], torch.float64),
        rows([1, -1], torch.int64), rows(1, torch.int64),
        rows(2, torch.int64), rows([0, -1], torch.int64),
        rows([[0, 1], [-1, -1]], torch.int32),
        torch.tensor([1, 3], device="cuda", dtype=torch.int64),
    ]
    baseline = [t.clone() for t in inputs]
    scalars = [0.5, 0.0, 1.0, 2, 0, 0]
    output = module.identity_preflight(*inputs, *scalars)
    assert output[-1].tolist() == [0, 10]
    assert output[4].tolist() == [1, 0]
    assert output[1].tolist() == [[1, -1], [-1, -1]]
    assert output[2].tolist() == [[2, -1], [-1, -1]]
    assert output[3].tolist() == [[2.0, 0.0], [0.0, 0.0]]
    for index, value in ((1, float("inf")), (2, float("nan")), (4, 2**31)):
        invalid = scalars.copy()
        invalid[index] = value
        with pytest.raises(RuntimeError):
            module.identity_preflight(*inputs, *invalid)
    with pytest.raises(RuntimeError, match="shape"):
        module.identity_preflight(*inputs[:-1], inputs[-1][:1], *scalars)
    assert all(torch.equal(x, y) for x, y in zip(inputs, baseline, strict=True))


@pytest.mark.skipif(
    os.environ.get("EIEL_HAPB_V2_EXPERIMENTAL") != "1", reason="HAPB V2 is opt-in"
)
def test_hapb_nx64_and_nx1_bad_slots_are_local(tmp_path: Path) -> None:
    from engine.perf.hapb_v2.experimental_extension_v1 import compile_experimental_extension_v1

    module = compile_experimental_extension_v1(output_dir=tmp_path)
    packs = torch.zeros((3, 9991), device="cuda", dtype=torch.float32)
    observations = torch.zeros((3, 83), device="cuda", dtype=torch.float32)
    slots = torch.tensor([0, -1, 1], device="cuda")
    drives = torch.zeros((1, 4), device="cuda", dtype=torch.float32)
    scalar = torch.ones(1, device="cuda", dtype=torch.float32)
    args = [packs, observations, slots, drives, scalar, scalar, scalar, *([1.0] * 5)]
    outputs = []
    for evaluate in (
        module.eiel_hapb_v2_nx1_policy_logits_experimental_v1,
        module.eiel_hapb_v2_nx64_policy_logits_experimental_v1,
    ):
        result = evaluate(*args)
        assert torch.isfinite(result[0]).all() and torch.isnan(result[1:]).all()
        outputs.append(result[0])
        with pytest.raises(RuntimeError, match="slot parameter shape"):
            evaluate(*args[:3], drives[:, :3].contiguous(), *args[4:])
    assert torch.equal(outputs[0], outputs[1])
    assert outputs[0].sum().item() == 1.0


def test_scripted_observation_detects_bad_slot(tmp_path: Path) -> None:
    from perf.cxxbackbone8r_generation_island import load_generation_island_cuda_extension

    module = load_generation_island_cuda_extension(build_directory=tmp_path)
    observe = module.cxxbackbone8r_patch_observation_frame_cuda_v1
    ids = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    slots = torch.tensor([0, -1], device="cuda", dtype=torch.int32)
    grid = ids.view(1, 2)
    patch = torch.zeros_like(grid, dtype=torch.float32)
    resource = torch.ones(2, device="cuda", dtype=torch.float32)
    tensors = [
        ids, slots, torch.zeros_like(ids), ids, grid, torch.zeros_like(grid),
        resource, resource, *([patch] * 6),
    ]
    args = [1., 1., 1., 1., 1., 1, False, True, 0., 1.]
    frame = observe(*tensors, 1, *args)
    assert torch.isfinite(frame[0]).all() and torch.isnan(frame[1]).all()
    assert frame[0, -2:].tolist() == [1., 1.]
    with pytest.raises(RuntimeError, match="observation dimensions"):
        observe(*tensors, 2**62, *args)
