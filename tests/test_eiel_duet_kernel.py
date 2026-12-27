"""Assertion fixtures on synthetic controllers and reserved development origins."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(not shutil.which("g++"), reason="requires C++20")
@pytest.mark.parametrize("units", [2, 3, 6])
def test_duet_kernel(tmp_path, units):
    source = Path(__file__).resolve().parents[1] / "examples/research/duet/checks.cpp"
    binary = tmp_path / "duet-checks"
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                    f"-DDUET_UNITS={units}", source, "-o", binary], check=True)
    subprocess.run([binary], check=True, cwd=tmp_path)
