"""Operation, negative, and exchange checks. No science dispatch or GPU."""
import json
from pathlib import Path
import struct
import subprocess

import pytest

from . import checkpoint as cp, runner, verify
from .specialize import generate


def test_native_controller(tmp_path):
    generate(tmp_path)
    here = Path(__file__).parent.resolve()
    target = tmp_path / "operations"
    subprocess.run([runner.CXX, "-std=c++20", *runner.FLAGS, "-I", tmp_path, "-I", here,
                    here/"test_controller.cpp", here.parent/"experience/cuda/reference.cpp",
                    "-o", target], check=True)
    subprocess.run([target], check=True)


def test_sealed_transfer_rejects_stale_or_corrupt_bytes():
    req = json.loads((Path(__file__).parent/"request.json").read_text())
    config = runner.configuration(req, 5, "masked")
    state = bytearray(cp.SIZE)
    state[cp.ROW:cp.ROW+len(config)] = config
    struct.pack_into("<5Q", state, 8, 3, 257, 256, 0, 3)
    source, model = "f1"*32, "1b"*32
    blob = cp.seal(state, source, model, 3)
    assert cp.restore(blob, source, model, 3, config) == state
    for invalid in [blob[1:], b"X"+blob[1:], blob[:-3]+b"abc", blob+b"\x00"]:
        with pytest.raises(ValueError):
            cp.restore(invalid, source, model, 3, config)
    for args in [(model, model, 3, config), (source, source, 3, config),
                 (source, model, 4, config), (source, model, 3, bytes(92))]:
        with pytest.raises(ValueError):
            cp.restore(blob, *args)
    with pytest.raises(ValueError):
        cp.restore(cp.seal(state, source, model, 4), source, model, 4, config)
    for field in cp.LAYOUT:
        bad = state.copy()
        bad[cp.LAYOUT[field][0]] ^= 1
        with pytest.raises(ValueError, match=rf"tick=3 .*{field}\[0\]"):
            cp.compare(state, bad, 3, "5/active", "restart")


def test_same_route_or_changed_tick_cannot_pass():
    world = dict(origin=1, arm="active", trajectory=["a", "b"])
    receipt = dict(semantic_sha256="model", source_sha256="source", route_id="cpu",
                   result=dict(worlds=[world]))
    with pytest.raises(ValueError, match="different native"):
        verify.compare(receipt, receipt, trace=True)
    other = dict(receipt, route_id="cuda", result=dict(worlds=[dict(world, trajectory=["a", "x"])]))
    with pytest.raises(ValueError, match="tick=2"):
        verify.compare(receipt, other, trace=True)
