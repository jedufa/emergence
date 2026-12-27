"""Development-only audit of immediate counterfactual intake."""
from pathlib import Path
import subprocess


def test_unilateral_gather(tmp_path):
    exe = tmp_path / "uptake"
    source = Path(__file__).with_name("uptake_check.cpp")
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", source, "-o", exe],
                   check=True)
    assert subprocess.check_output([exe], text=True) == "1558\n"
