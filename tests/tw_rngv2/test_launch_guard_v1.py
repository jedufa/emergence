"""Contract coverage for the three standalone RNGV2 CUDA entry points."""

from __future__ import annotations

import os

import pytest
import torch

from engine.hapb_rngv2 import cuda as hapb
from engine.hapb_rngv2.oracle import HapbOracle
from engine.tensor_world import c5_rngv2_cuda as c5
from engine.tw_rngv2 import cuda as tw
from engine.tw_rngv2.contract import NAMESPACE_DEFAULT, SEMANTIC_EPOCH
from engine.tw_rngv2.oracle import PrototypeOracle
from engine.tw_rngv2.philox import philox4x32_10


cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("EIEL_TWRNGV2_GPU") != "1",
    reason="exclusive GPU admission not granted for TW-RNGV2 CUDA tests",
)


def test_native_launch_guards_are_part_of_extension_identity() -> None:
    for backend in (tw, hapb, c5):
        sources = c5._BINDING_FILES if backend is c5 else backend._SOURCE_BINDING_FILES
        assert any(path.name == "launch_guard.cuh" for path in sources)
        assert len(backend.cuda_source_digest()) == 64


@pytest.mark.parametrize("value", [True, -1, 2**64, 1.5, "1"])
def test_wrappers_reject_namespace_and_round_coercion_before_launch(value) -> None:
    for backend, oracle in ((tw, PrototypeOracle), (hapb, HapbOracle)):
        with pytest.raises(ValueError):
            oracle(value)
        with pytest.raises(ValueError):
            backend.generate_device(
                world=None, domain=None, epoch=None, subject=None, tick=None,
                operation=None, n_values=None, namespace_key=value, module=object(),
            )
        with pytest.raises(ValueError):
            backend.philox_device(None, None, rounds=value, module=object())
    with pytest.raises(ValueError):
        philox4x32_10((0,) * 4, (0,) * 2, rounds=value)
    with pytest.raises(ValueError):
        c5.mutate_planned_births_cuda_v2(
            world_uid=0, absolute_tick=0, namespace=value,
            plans=((1, 2, (0.0,) * 8, (0.0,) * 8, 0.1, 0.1, 0),),
        )


@cuda_required
@pytest.mark.parametrize("backend", [tw, hapb])
def test_native_launch_validates_all_rows_and_records_on_current_stream(backend) -> None:
    module = backend.load_cuda_extension()
    counters = torch.zeros((2, 4), dtype=torch.uint32, device="cuda")
    keys = torch.zeros((2, 2), dtype=torch.uint32, device="cuda")
    for first, second, rounds in (
        (counters.cpu(), keys, 10),
        (counters, keys.cpu(), 10),
        (counters, keys[:1], 10),
        (counters, keys.long(), 10),
        (counters, keys.t(), 10),
        (counters.flatten(), keys, 10),
        (counters, keys, 17),
    ):
        with pytest.raises(RuntimeError):
            module.philox(first, second, rounds)
    assert module.philox(counters[:0], keys[:0], 10).shape == (0, 4)
    w = torch.zeros(2, dtype=torch.uint32, device="cuda")
    u = torch.zeros(2, dtype=torch.uint64, device="cuda")
    with pytest.raises(RuntimeError, match="n_values"):
        module.generate(w, w, w, u, u, w, u[:1], NAMESPACE_DEFAULT)

    # Replaying a captured call after replacing the source detects launches
    # incorrectly dispatched to the default stream outside the graph.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        module.philox(counters, keys, 10)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = module.philox(counters, keys, 10)
    counters.fill_(1)
    graph.replay()
    expected = philox4x32_10((1,) * 4, (0,) * 2)
    assert output.tolist() == [list(expected)] * 2


@cuda_required
def test_native_mutation_rejects_mismatched_genes_or_rates() -> None:
    module = c5.load_v2_mutation_extension()
    world = torch.zeros(2, dtype=torch.uint32, device="cuda")
    tick = torch.zeros(2, dtype=torch.uint64, device="cuda")
    genes = torch.zeros((2, 8), dtype=torch.float64, device="cuda")
    rate = torch.zeros(2, dtype=torch.float64, device="cuda")
    for mate, other_rate, epoch in (
        (genes[:1], rate, SEMANTIC_EPOCH),
        (genes, rate[:1], SEMANTIC_EPOCH),
        (genes.cpu(), rate, SEMANTIC_EPOCH),
        (genes, rate.float(), SEMANTIC_EPOCH),
        (genes, rate, 65536),
    ):
        with pytest.raises(RuntimeError):
            module.mutate(
                world, tick, tick, genes, mate, rate, other_rate, NAMESPACE_DEFAULT, epoch
            )

    genes = (0.1, -0.2, 10., 1., 0.4, 0.02, 0.5, 0.1)
    args = dict(
        world_uid=0, absolute_tick=4,
        plans=((7, 3, genes, genes, 0.2, 0.2, 0), (3, 7, genes, genes, 1., 1., 0)),
    )
    assert c5.mutate_planned_births_cuda_v2(**args) == c5.mutate_planned_births_v2(**args)
