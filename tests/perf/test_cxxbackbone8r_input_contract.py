"""Argument failures must precede mutation in scripted native action islands."""

from __future__ import annotations

import shutil

import pytest
import torch

from perf.cxxbackbone8r_generation_island import load_generation_island_extension


@pytest.fixture(scope="module")
def island(tmp_path_factory: pytest.TempPathFactory):
    if not shutil.which("ninja") or not shutil.which("c++"):
        pytest.skip("native Torch extension toolchain unavailable")
    return load_generation_island_extension(build_directory=tmp_path_factory.mktemp("island"))


def _rows():
    return [
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([[0, -1]], dtype=torch.int32),
        torch.tensor([[1, 0]], dtype=torch.int32),
        torch.tensor([3.]),
        torch.tensor([2.]),
        torch.tensor([0.]),
        torch.tensor([0.]),
    ]


def _act(island, rows):
    return island.cxxbackbone8r_flat_apply_actions_cpu_v1(
        *rows, 1., 1., 1., 1., 1., 1., 10., 4.
    )


@pytest.mark.parametrize("case", ["id", "xy", "energy", "food", "action", "alias"])
def test_action_rejects_bad_rows_before_changing_grid(island, case: str) -> None:
    rows = _rows()
    if case == "id":
        rows[0][0] = 9
    elif case == "xy":
        rows[2][0] = -1
    elif case == "energy":
        rows[6] = rows[6][:0]
    elif case == "food":
        rows[5] = rows[5][:, :1]
    elif case == "action":
        rows[1][0] = 99
    else:
        rows[3] = rows[4].view(-1)[:1]
    before = [t.clone() for t in rows]
    with pytest.raises(RuntimeError):
        _act(island, rows)
    for tensor, expected in zip(rows, before, strict=True):
        assert torch.equal(tensor, expected)


def test_latched_death_cannot_harvest_again(island) -> None:
    rows = _rows()
    rows[1].fill_(5)
    rows[6].fill_(1)
    dead, energy, *_ = _act(island, rows)
    assert dead.all() and energy[0] == 0 and rows[4][0, 0] == -1
    rows[6] = energy
    rows[1].fill_(4)
    dead, energy, _, gains, *_ = _act(island, rows)
    assert dead.all() and energy[0] == gains[0] == 0
    assert rows[5][0, 0] == 1


def test_observation_rejects_invalid_slot_and_overflowing_radius(island) -> None:
    rows = _rows()[:8]
    rows[1].zero_()
    observe = island.cxxbackbone8r_flat_observation_frame_cpu_v1
    assert observe(*rows, 1, 10., 2.).shape == (1, 11)
    with pytest.raises(RuntimeError, match="radius"):
        observe(*rows, 2**62, 10., 2.)
    rows[1].fill_(-1)
    with pytest.raises(RuntimeError, match="slot"):
        observe(*rows, 1, 10., 2.)
