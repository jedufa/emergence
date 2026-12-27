"""Compile the deterministic ecology checks, including native layout parity."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(not shutil.which("g++"), reason="requires C++20")
def test_transport_and_geometry(tmp_path):
    exe = tmp_path / "ecology-checks"
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                    Path(__file__).with_name("checks.cpp"), "-o", exe], check=True)
    subprocess.run([exe], check=True)
