"""Reconcile owner-provided ERG summary exports against verified projections.

Use a separate private folder containing <panel>.summary files. The gateway
holds the native receipt bytes. This check compares receipt references and
the exact exported bytes. It neither contacts ERG nor reruns a simulation.
"""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from . import verify as v
else:
    import verify as v

PRIVATE = {"job_id", "snapshot_id", "artifact_ids"}


def check_export(record, raw):
    v.require(record["state"] == "completed" and record["audit_state"] == "verified_complete",
              "no verified completion")
    v.require(hashlib.sha256(raw).hexdigest() == record["export_sha256"], "export digest")
    s = json.loads(raw, object_pairs_hook=v.unique)
    for k in ("job_id", "snapshot_id"):
        v.require(isinstance(s[k], str) and s[k], "missing private identity")
    v.require(isinstance(s["artifact_ids"], list) and s["artifact_ids"], "no artifacts")
    projected = {k: val for k, val in s.items() if k not in PRIVATE}
    # Avoid accepting JSON true in place of 1, or 0.0 in place of 0.
    v.require(json.dumps(projected, sort_keys=True, allow_nan=False)
              == json.dumps(record["summary"], sort_keys=True, allow_nan=False), "projection differs")
    return s["job_id"], s["snapshot_id"]


def check_all(folder, panels):
    jobs, snapshots = set(), set()
    for name, (_, record) in panels.items():
        if record["state"] == "held":
            continue
        path = folder / (name + ".summary")
        v.require(path.is_file() and not path.is_symlink(), f"missing export for {name}")
        job, snapshot = check_export(record, path.read_bytes())
        v.require(job not in jobs and snapshot not in snapshots, "duplicate job or snapshot")
        jobs.add(job)
        snapshots.add(snapshot)
    v.require(jobs, "no completed exports")
    return len(jobs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print("Matched private ERG exports", check_all(cli.parse_args().folder, v.verify()))
