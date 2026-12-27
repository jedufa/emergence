"""Compile and run the native stream invariants on development origins."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(not shutil.which("g++"), reason="requires C++20")
@pytest.mark.parametrize("width", [2, 4, 6])
def test_native_delay_stream(tmp_path, width):
    source = Path(__file__).resolve().parents[1] / "examples/research/delay/checks.cpp"
    binary = tmp_path / "checks"
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", f"-DSTREAM_WIDTH={width}",
                    source, "-o", binary], check=True)
    subprocess.run([binary], check=True, cwd=tmp_path)
