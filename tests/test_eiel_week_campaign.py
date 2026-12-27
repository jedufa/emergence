"""Exercise the Linux campaign without requiring NVIDIA hardware."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import sys
from types import SimpleNamespace

import pytest

from examples.research.week import campaign


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    """Use actual subprocesses, I/O, tuning, locking and recovery with a tiny fake runner."""
    root = tmp_path / "run"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    smi = bindir / "nvidia-smi"
    smi.write_text('#!/bin/sh\necho "GPU-test, Device, 1, 7.5, 6000, 5700, 59, 92"\n')
    smi.chmod(0o700)
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("TEST_CAMPAIGN_DIR", str(root))
    analyzer = tmp_path / "analyze.py"
    analyzer.write_text("import sys\nfrom pathlib import Path\n"
                        "(Path(sys.argv[1]) / 'report.md').write_text('test')\n")
    monkeypatch.setattr(campaign, "HERE", tmp_path)
    monkeypatch.setattr(campaign, "sources", lambda: {"test": "1"})
    monkeypatch.setattr(campaign, "FREE_DISK", 0)

    def inputs(start, n):
        return [(i, 0, 1, 1, 0, 50, 64) for i in range(start, start + n)]

    def validate(cases, rows):
        assert [tuple(map(int, row[:7])) for row in rows] == cases

    fields = (*"abcdefg", "alive", "births", "breeders", "attempts", "spoiled", "reads", "mutations", "hash")
    panel_fields = fields + tuple("late_" + key for key in fields)
    plan = SimpleNamespace(HEADER=fields, PANEL_HEADER=panel_fields, BUNDLE=16, TOTAL=96,
                           extension=lambda ticks: ticks, validate_panel=validate,
                           batch=inputs, calibration=lambda n: inputs(1000, n), validate=validate)
    monkeypatch.setattr(campaign, "plan", plan)
    monkeypatch.setattr(campaign.analyze, "plan", plan)
    monkeypatch.setattr(campaign, "HEADER", (",".join(panel_fields) + "\n").encode())

    def build(directory, arch, check_stop):
        assert arch == "75"
        script = """import os, sys
from pathlib import Path
gpu = Path(sys.argv[0]).name == "runner"
if gpu and os.environ.get("CUDA_VISIBLE_DEVICES") != "GPU-test":
    sys.exit(1)
root = Path(os.environ["TEST_CAMPAIGN_DIR"])
effect = (root / "inject").read_text() if (root / "inject").exists() else ""
rows = sys.stdin.read().splitlines()
real = int(rows[0].split(",")[0]) < 1000
if gpu and effect == "oom" and real and len(rows) > 16:
    sys.exit(75)
if gpu and real and effect == "stop":
    (root / "STOP").touch()
if gpu and real and effect == "error":
    sys.exit(1)
if gpu and real and effect == "short":
    rows.pop()
for line in rows * (2 if "--follow" in sys.argv else 1):
    bad = gpu and (effect == "parity" or (effect == "spot" and real))
    print(line + (",0" if effect == "empty" else ",1") * 7 + (",wrong" if bad else ",ok"))
"""
        for name in ("runner", "reference"):
            file = directory / name
            file.write_text("#!" + sys.executable + "\n" + script)
            file.chmod(0o700)
        return {}

    monkeypatch.setattr(campaign, "build", build)
    signals = {n: signal.getsignal(n) for n in (signal.SIGINT, signal.SIGTERM)}
    args = ["--root", str(root), "--max-width", "32", "--max-cases", "64"]
    try:
        # Initialize the run's manifest before placing test-only control files.
        root.mkdir()
        campaign.Campaign(campaign.arguments(args))
        yield root, args
    finally:
        for n, handler in signals.items():
            signal.signal(n, handler)


def test_real_chunk_commit_stop_resume_and_oom(simulated):
    root, args = simulated
    (root / "inject").write_text("stop")
    campaign.main(args)
    receipt = campaign.read_json(root / "status.json")
    assert receipt["state"] == "paused" and receipt["cases"] == 32
    assert (root / "report.md").exists()
    (root / "chunks" / "aborted.csv.part").write_text("no data")
    (root / "inject").write_text("oom")
    campaign.main(args)
    status = campaign.read_json(root / "status.json")
    assert status["state"] == "complete" and status["cases"] == 64
    assert status["width"] == 16 and status["seconds"] > receipt["seconds"]
    files = sorted((root / "chunks").glob("*.csv"))
    assert [int(f.name.split("-")[0]) for f in files] == [0, 32, 48]
    assert campaign.recover(root) == 64
    files[0].write_bytes(files[0].read_bytes().replace(b"ok", b"xx"))
    with pytest.raises(ValueError, match="digest"):
        campaign.main(args)


@pytest.mark.parametrize(("fault", "error", "reason"), [
    ("parity", ValueError, "mismatch"), ("spot", ValueError, "mismatch"),
    ("error", RuntimeError, "exited"), ("short", ValueError, "incomplete"),
    ("empty", ValueError, "did not exercise alive"),
])
def test_failure_never_commits_partial_results(simulated, fault, error, reason):
    root, args = simulated
    (root / "inject").write_text(fault)
    with pytest.raises(error, match=reason):
        campaign.main(args)
    assert campaign.read_json(root / "status.json")["state"] == "failed"
    assert not list((root / "chunks").glob("*.csv"))


def test_lock_source_and_missing_tail_guards(simulated, monkeypatch):
    root, args = simulated
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="already running"):
            campaign.main(args)
        campaign.main(args + ["--stop"])
        assert (root / "STOP").is_file()
    (root / "status.json").write_text(json.dumps({"cases": 16}))
    with pytest.raises(ValueError, match="missing"):
        campaign.main(args)
    monkeypatch.setattr(campaign, "sources", lambda: {"test": "2"})
    with pytest.raises(ValueError, match="source differs"):
        campaign.main(args)


def test_thermal_and_disk_pauses(simulated, monkeypatch):
    root, args = simulated
    run = campaign.Campaign(campaign.arguments(args))
    run.launch_device = "GPU-test"
    reading = campaign.device("0")
    monkeypatch.setattr(campaign, "device", lambda _: {**reading, "temperature.gpu": 88})
    with pytest.raises(campaign.Pause, match="88"):
        run.watch()
    monkeypatch.setattr(campaign, "FREE_DISK", 2**60)
    with pytest.raises(campaign.Pause, match="reserve"):
        run.before()
    assert campaign.capacity(reading, 8192) == 8192
    assert campaign.capacity({**reading, "memory.free": 512}, 8192) == 0


@pytest.mark.skipif(not shutil.which("g++"), reason="requires C++20")
def test_real_cpu_smoke(capsys):
    campaign.main(["--smoke-cpu"])
    assert "CPU smoke passed" in capsys.readouterr().out


def test_setup_respects_stop_request_and_missing_gpu_is_explicit(simulated, monkeypatch, tmp_path):
    root, args = simulated
    run = campaign.Campaign(campaign.arguments(args))
    run.stop_file.touch()
    with pytest.raises(campaign.Pause, match="Stop requested"):
        run.prepare(tmp_path)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="nvidia-smi is missing"):
        campaign.device("0")


def test_production_checks_rotate_arms_and_include_live_starts():
    rows = [["0"] * 8 for _ in range(32)]
    for row in rows[16:]:
        row[7] = "2"
    pairs = [campaign.spot_lanes(i * 65536, rows) for i in range(16)]
    assert {second for _, second in pairs} == set(range(16, 32))
    assert all(first != second for first, second in pairs)


def test_resume_preserves_peaks_and_completed_repeat_skips_device(simulated, monkeypatch):
    root, args = simulated
    status_path = root / "status.json"
    (root / "inject").write_text("stop")
    campaign.main(args)
    initial = campaign.read_json(status_path)
    assert initial["state"] == "paused"
    assert initial["sampled_peak_gpu_percent"] == 92
    assert initial["sampled_peak_temperature_c"] == 59
    assert initial["sampled_peak_device_used_mib"] == 300
    old = initial["gpu"]
    monkeypatch.setattr(campaign, "device", lambda _: {
        **old, "memory.free": 5800, "temperature.gpu": 42, "utilization.gpu": "50",
    })
    (root / "inject").unlink()
    campaign.main(args)
    completed = campaign.read_json(status_path)
    assert completed["state"] == "complete"
    assert completed["receipt"] != initial["receipt"]
    assert (root / completed["receipt"]).exists()
    assert completed["seconds"] > initial["seconds"]
    assert completed["gpu"]["temperature.gpu"] == 42
    assert all(completed[k] == v for k, v in initial.items() if k.startswith("sampled_peak_"))
    assert all(32 <= i < 64 for i in completed["last_cpu_spot_indices"])
    monkeypatch.setattr(campaign, "device", lambda _: pytest.fail("unexpected GPU access"))
    campaign.main(args)
    repeat = campaign.read_json(status_path)
    for k in ("receipt", "cases", "seconds", "width", "k", "gpu", "case_rate",
              "sampled_peak_gpu_percent", "sampled_peak_temperature_c",
              "sampled_peak_device_used_mib", "last_cpu_spot_indices"):
        assert completed[k] == repeat[k], k


def test_recover_after_rename_before_status_publish(simulated, monkeypatch):
    root, args = simulated
    original = campaign.atomic

    def interrupt(path, data):
        original(path, data)
        if path.suffix == ".csv":
            raise KeyboardInterrupt

    monkeypatch.setattr(campaign, "atomic", interrupt)
    with pytest.raises(KeyboardInterrupt):
        campaign.main(args)
    interrupted = campaign.read_json(root / "status.json")
    assert interrupted["state"] == "committing" and interrupted["cases"] == 0
    assert interrupted["seconds"] > 0
    monkeypatch.setattr(campaign, "atomic", original)
    campaign.main(args)
    final = campaign.read_json(root / "status.json")
    assert final["cases"] == 64 and final["seconds"] > interrupted["seconds"]
    assert campaign.read_json(root / final["receipt"])["start"] == 32
    assert len(list((root / "chunks").glob("*.csv"))) == 2


@pytest.mark.parametrize("seconds", [-1, None, "12", True, float("nan"), float("inf")])
def test_bad_production_clock_is_not_a_fresh_budget(simulated, seconds):
    root, args = simulated
    (root / "status.json").write_text(json.dumps({"seconds": seconds}))
    with pytest.raises(ValueError, match="cumulative production time"):
        campaign.main(args)


def test_second_spot_prefers_an_origin_reaching_the_held_out_period():
    rows = [["0"] * 9 for _ in range(32)]
    for row in rows:
        row[7] = "1"
    rows[24][8] = "1"
    assert campaign.spot_lanes(0, rows)[1] == 24
