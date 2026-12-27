"""Exercise ordinary motor interventions and whole-origin panel checks."""
import csv
from pathlib import Path
import shutil
import subprocess

import pytest

pytest.importorskip("pandas")
from examples.research.run_patch_memory import HEADERS, verified


@pytest.mark.skipif(not shutil.which("g++"), reason="requires a C++20 compiler")
def test_rare_marker_cannot_change_sham_population(tmp_path):
    source = Path(__file__).parents[1] / "examples/research/patch_memory.cpp"
    exe = tmp_path / "patch"
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", source,
                    "-o", exe], check=True)

    def simulate(*args):
        return subprocess.check_output([exe, "0", *args], text=True).splitlines()

    mixed = [line.split(",") for line in simulate("invasion")]
    assert len(mixed) == 25
    starts = [line for line in mixed if line[2] == "0"]
    assert len(starts) == 5 and all(line[3:7] == ["512", "32", "512", "32"] for line in starts)
    # Frozen neutral trajectory. A carrier designation alone cannot veto an extra gather.
    assert mixed[4] == ["61000021", "skip", "2500", "512", "32", "512", "0", "0",
                        "15016", "425", "0"]
    challenge = list(csv.DictReader([HEADERS["challenge"], *simulate("challenge")]))
    assert len(challenge) == 15
    assert all(int(r["overrides"]) == 0 for r in challenge if r["arm"] == "clock")
    assert all(int(r["copies"]) == 32 for r in challenge if r["tick"] == "0")
    windows = list(csv.DictReader([HEADERS["windows"], *simulate("windows")]))
    assert len(windows) == 21
    for row in windows:
        if row["arm"] in {"clock", "cautious"}:
            assert int(row["bad_attempts"]) == 0
        if row["arm"] == "clock":
            assert int(row["good_attempts"]) == 0 and row["exposed"] == row["vetoes"]


def test_reject_incomplete_origin_panel(tmp_path):
    path = tmp_path / "fixed.csv"
    path.write_text(HEADERS["fixed"] + "\n50000017,ordinary,0,0,0,0,0,0,0,0,0,0,0\n")
    with pytest.raises(AssertionError):
        verified(tmp_path, "fixed")
