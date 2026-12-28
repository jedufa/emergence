"""A stopped evidence fixture exercises the exact projection/ownership boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from tools.assist import research
from . import observe, wire
from .coordinator import Coordinator
from .policy import Policy
from .test_gateway import NOW, REVISION, http, owner_policy


def fixture(root):
    spec = dict(name="fixture", backend="cuda", first=10, field_first=20, stride=1,
                founders=1, prefix=2, ticks=1,
                arms=[["blank", 0, 0, 0], ["copy", 1, 0, 0]], contrasts=[["copy", "blank"]])
    native = research.artifacts(spec)["plan.txt"]
    manifest = wire.encode(dict(plan_sha256=wire.sha(native), source="b" * 64, commit=REVISION))
    (root / "inputs").mkdir(parents=True)
    (root / ".lock").touch()
    (root / "inputs/manifest.json").write_bytes(manifest)
    (root / "inputs/plan.txt").write_bytes(native)
    launch = b'{"protected":"data"}'
    launch_id = wire.sha(launch)
    (root / f"launch-{launch_id}.json").write_bytes(launch)
    payload = (b"seed,mode,law,intervention,field,prefix,ticks,entry_active,active,dev_ticks,live_ticks\n"
               b"10,0,0,0,20,2,1,1,0,2,1\n10,1,0,0,20,2,1,1,1,2,1\n")
    receipt = wire.encode(dict(count=2, launch=launch_id, sha256=wire.sha(payload)))
    batch = root / "chunks" / f"000000000000-{wire.sha(receipt)}"
    batch.mkdir(parents=True)
    (batch / "receipt.json").write_bytes(receipt)
    (batch / "results.csv").write_bytes(payload)
    audit = dict(manifest=wire.sha(manifest), total=2, completed=2, batches=1,
                 logical_world_ticks=6, physical_world_ticks=6, batch_seconds=0)
    return spec, audit


def test_native_projection_is_scoped_idempotent_and_read_only(tmp_path):
    root, checkout = tmp_path / "native", tmp_path / "checkout"
    root.mkdir()
    checkout.mkdir()
    path = tmp_path / "policy.json"
    owner_policy(path)
    spec, audit = fixture(root)
    def contents():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    before = contents()
    with patch.object(observe.subprocess, "check_output", return_value=REVISION+"\n"), patch.object(observe.subprocess, "run") as verify:
        verify.return_value.stdout = wire.encode(audit)
        manifest, rows, receipts, result = observe.read_stopped(root, checkout, spec, audit["manifest"], REVISION)
        assert verify.call_args.args[0][-1] == "--verify"
    assert contents() == before
    fields = observe.reduced_panel(spec, "blank", rows)
    with Coordinator(tmp_path / "store", Policy(path), clock=lambda: NOW, revision=REVISION) as service, http(service) as (client, other):
        job = service.import_observation("researcher", fields, manifest, result, receipts)
        assert job == service.import_observation("researcher", fields, manifest, result, receipts)
        summary = client.call("get_summary", resource_id=job["id"])[1]
        assert summary["contrasts"][0]["effect"] == 1
        assert summary["committed_rows"] == 2
        assert other.call("get_job", resource_id=job["id"])[0] == 404
        assert str(root).encode() not in wire.encode(summary)


def test_native_observer_rejects_symbolic_link(tmp_path):
    root = tmp_path / "native"
    root.mkdir()
    spec, audit = fixture(root)
    run_plan = root / "inputs/plan.txt"
    moved = tmp_path / "other-plan.txt"
    run_plan.rename(moved)
    run_plan.symlink_to(moved)
    with patch.object(observe.subprocess, "check_output", return_value=REVISION+"\n"), pytest.raises(OSError):
        observe.read_stopped(root, tmp_path, spec, audit["manifest"], REVISION)


def test_original_verifier_accepts_launcher_fixture(tmp_path, monkeypatch):
    checkout = Path(__file__).resolve().parents[5]
    cuda = checkout / "examples/research/duet/experience/cuda"
    monkeypatch.syspath_prepend(str(cuda))
    from test_production import stubs

    spec = dict(name="fixture", backend="cuda", first=10, field_first=20, stride=1,
                founders=2, prefix=2400, ticks=400,
                arms=[["blank", 0, 0, 0], ["copy", 1, 0, 0]], contrasts=[["copy", "blank"]])
    native = tmp_path / "plan.txt"
    native.write_bytes(research.artifacts(spec)["plan.txt"])
    root = tmp_path / "native"
    env = dict(os.environ, **stubs(tmp_path))
    result = subprocess.run([sys.executable, "-BS", cuda / "production.py", "--root", root, "--plan", native],
                            env=env, timeout=15, capture_output=True)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    raw = (root / "inputs/manifest.json").read_bytes()
    manifest, rows, _, audit = observe.read_stopped(
        root, checkout, spec, wire.sha(raw), json.loads(raw)["commit"])
    assert audit["completed"] == len(rows) == 4
    assert manifest["plan_sha256"] == wire.sha(native.read_bytes())
