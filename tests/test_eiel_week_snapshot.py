"""Only synthetic CSV fixtures. No hardware, processes or campaign locks needed."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from examples.research.week import analyze, plan, snapshot


def write_chunk(root, start, count):
    # All origins already extinct at the switch. No controller is executed.
    data = [",".join(plan.PANEL_HEADER)]
    for case in plan.batch(start, count):
        one = list(map(str, case)) + ["0"] * (len(plan.HEADER) - 10) + ["0" * 16] * 3
        data.append(",".join(one * 2))
    raw = ("\n".join(data) + "\n").encode("ascii")
    path = root / "chunks" / f"{start:012d}-{count:06d}-{hashlib.sha256(raw).hexdigest()}.csv"
    path.write_bytes(raw)
    return path


@pytest.fixture
def live(tmp_path):
    root = tmp_path / "live"
    (root / "chunks").mkdir(parents=True)
    source = {f"examples/research/week/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (Path(plan.__file__), Path(analyze.__file__))}
    manifest = dict(commit=snapshot.PIN, bundle=plan.BUNDLE, total=plan.TOTAL,
                    schema=plan.PANEL_HEADER, source=source)
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "status.json").write_text(json.dumps(dict(cases=2048, state="running")))
    (root / "report.md").write_text("existing output")
    (root / "chunks" / "ignored.csv.part").write_text("in flight")
    write_chunk(root, 0, 512)
    write_chunk(root, 512, 1536)
    return root


def test_live_split_chunk_and_separate_aggregate_packet(live, tmp_path):
    def evidence():
        return {p: p.read_bytes() for p in live.rglob("*") if p.is_file()}

    before = evidence()
    out = tmp_path / "readout"
    text = subprocess.check_output(
        [sys.executable, "-B", "-E", "-s", snapshot.__file__,
         "--root", live, "--output", out, "--cycles", "1"], text=True)
    assert "1,024 worlds" in text and "0/64 origins" in text and "Repeated looks" in text
    assert evidence() == before
    with (out / "arms.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 64 * 16 and {row["n"] for row in rows} == {"1"}
    with zipfile.ZipFile(out / "snapshot.zip") as packet:
        assert set(packet.namelist()) == {
            "scope.txt", "report.md", "arms.csv", "contrasts.csv", "marker_survival.csv"}
    with pytest.raises(ValueError, match="already exists"):
        snapshot.snapshot(live, out, 1)


def test_same_prefix_digest_across_widths_and_no_later_read(live):
    _, digest = snapshot.read_prefix(live, 1)
    for path in (live / "chunks").glob("*.csv"):
        path.unlink()
    write_chunk(live, 0, 1024)
    write_chunk(live, 1024, 1024).write_bytes(b"bad")
    assert snapshot.read_prefix(live, 1)[1] == digest
    with pytest.raises(ValueError, match="digest"):
        snapshot.read_prefix(live, 2)


def test_no_shortcuts_on_unfinished_or_invalid_data(live, tmp_path):
    out = tmp_path / "result"
    with pytest.raises(ValueError, match="need 3,072"):
        snapshot.snapshot(live, out, 3)
    with pytest.raises(ValueError, match="cycles"):
        snapshot.snapshot(live, out, 0)
    next((live / "chunks").glob("000000000512-*.csv")).unlink()
    with pytest.raises(ValueError, match="missing"):
        snapshot.snapshot(live, out, 1)
    assert not out.exists()


def test_refuse_output_alias_failed_status_and_reader_drift(live, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(live, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        snapshot.snapshot(live, alias / "overlap", 1)
    (live / "status.json").write_text('{"cases":2048,"state":"failed"}')
    with pytest.raises(ValueError, match="failure"):
        snapshot.read_prefix(live, 1)
    path = live / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["source"]["examples/research/week/analyze.py"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="differs"):
        snapshot.read_prefix(live, 1)
