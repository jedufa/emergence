"""Owner-local, read-only import of a verified stopped vector4 panel."""
from contextlib import contextmanager
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

from tools.assist import research
from . import panel, wire

DIGEST = re.compile(r"[a-f0-9]{64}", re.ASCII)
BATCH = re.compile(r"[0-9]{12}-[a-f0-9]{64}", re.ASCII)
MAX_ROWS = 8192
MAX_BYTES = 64 * 1024 * 1024
MAX_CONTROL = 256 * 1024


@contextmanager
def directory(parent, name):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def regular(parent, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    stream = os.fdopen(fd, "rb")
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        stream.close()
        raise ValueError("unexpected evidence file identity")
    return stream


def bounded(parent, name, cap):
    with regular(parent, name) as stream:
        raw = stream.read(cap + 1)
        if len(raw) > cap:
            raise ValueError("evidence exceeds observation byte bound")
        return raw


def observed_cases(raw, expected):
    found = csv.DictReader(io.StringIO(raw.decode("ascii")))
    rows = []
    for row, case in zip(found, expected, strict=True):
        keys = ("seed", "mode", "law", "intervention", "field", "prefix", "ticks")
        if tuple(int(row[k]) for k in keys) != tuple(map(int, case.split())):
            raise ValueError("observed cases differ from the approved ordered assignments")
        entrants = int(row["entry_active"]) > 0
        alive = int(row["active"]) > 0
        if alive and not entrants:
            raise ValueError("invalid survivor without challenge entry")
        rows.append((entrants, alive, int(row["dev_ticks"]) + int(row["live_ticks"])))
    return rows


def inventory(root, native, expected_manifest):
    with directory(root, "inputs") as inputs:
        manifest = bounded(inputs, "manifest.json", MAX_CONTROL)
        manifest_id = wire.sha(manifest)
        if manifest_id != expected_manifest or bounded(inputs, "plan.txt", MAX_CONTROL) != native:
            raise ValueError("the approved manifest or native plan changed")
    result = json.loads(manifest)
    if result["plan_sha256"] != wire.sha(native):
        raise ValueError("native plan digest mismatch")
    expected = native.splitlines()
    rows, receipt_ids, launches = [], [], set()
    consumed = 0
    with directory(root, "chunks") as chunks:
        names = []
        with os.scandir(chunks) as entries:
            for index, entry in enumerate(entries):
                if index > MAX_ROWS + 8:
                    raise ValueError("too many entries in the approved campaign")
                if entry.name.startswith(".pending-"):
                    continue
                if not BATCH.fullmatch(entry.name):
                    raise ValueError("unknown batch entry")
                names.append(entry.name)
        for folder in sorted(names):
            with directory(chunks, folder) as batch:
                receipt = bounded(batch, "receipt.json", min(MAX_CONTROL, MAX_BYTES - consumed))
                digest = wire.sha(receipt)
                if folder != f"{len(rows):012d}-{digest}":
                    raise ValueError("noncontiguous or changed batch receipt")
                consumed += len(receipt)
                claim = json.loads(receipt)
                launch = claim["launch"]
                if not DIGEST.fullmatch(launch):
                    raise ValueError("invalid launch reference")
                if launch not in launches:
                    launch_raw = bounded(root, f"launch-{launch}.json", min(MAX_CONTROL, MAX_BYTES - consumed))
                    consumed += len(launch_raw)
                    if wire.sha(launch_raw) != launch:
                        raise ValueError("changed launch receipt")
                    launches.add(launch)
                payload = bounded(batch, "results.csv", MAX_BYTES - consumed)
                consumed += len(payload)
                end = len(rows) + claim["count"]
                if end > len(expected) or wire.sha(payload) != claim["sha256"]:
                    raise ValueError("invalid sealed payload")
                rows.extend(observed_cases(payload, expected[len(rows):end]))
                receipt_ids.append(digest)
    if len(rows) != len(expected):
        raise ValueError("read-only commissioning requires a complete panel")
    try:
        bounded(root, "status.json", MAX_CONTROL)
    except FileNotFoundError:
        pass
    return result, rows, receipt_ids


def read_stopped(root, checkout, spec, expected_manifest, expected_revision):
    """Use the original source verifier under a held shared native lock."""
    if not DIGEST.fullmatch(expected_manifest):
        raise ValueError("expected manifest digest is required")
    root, checkout = Path(root).absolute(), Path(checkout).absolute()
    if root.resolve() != root or checkout.resolve() != checkout:
        raise ValueError("observation paths must be exact and cannot traverse aliases")
    observed_revision = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if observed_revision != expected_revision:
        raise ValueError("the installed verifier revision differs")
    if spec["backend"] != "cuda" or spec["founders"] * len(spec["arms"]) > MAX_ROWS:
        raise ValueError("unsupported matched vector4 observation")
    native = research.artifacts(spec)["plan.txt"]
    verifier = checkout / "examples/research/duet/experience/cuda/production.py"
    with directory(None, str(root)) as source, regular(source, ".lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        manifest, rows, batch_ids = inventory(source, native, expected_manifest)
        if manifest["commit"] != expected_revision:
            raise ValueError("the native manifest binds a different source revision")
        info = os.fstat(source)
        audited = subprocess.run([sys.executable, "-BS", verifier, "--root", root, "--verify"],
                                 capture_output=True, check=True, timeout=30)
        current = root.stat()
        if (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError("native root identity changed during observation")
        native_audit = json.loads(audited.stdout)
    ticks = sum(r[2] for r in rows)
    if (native_audit["manifest"] != expected_manifest
            or native_audit["completed"] != native_audit["total"]
            or native_audit["completed"] != len(rows)
            or native_audit["logical_world_ticks"] != ticks
            or native_audit["batches"] != len(batch_ids)):
        raise ValueError("native audit and projection disagree")
    return manifest, rows, batch_ids, native_audit


def reduced_panel(spec, control, rows):
    labels = [arm[0] for arm in spec["arms"]]
    contrasts = {frozenset(pair) for pair in spec["contrasts"]}
    if control not in labels or contrasts != {frozenset((label, control)) for label in labels if label != control}:
        raise ValueError("the approved matched controls must cover exactly the frozen comparisons")
    proposal = {"parameters": {"arms": [{"arm_id": label} for label in labels], "control_arm": control,
                               "founders": spec["founders"]}}
    return dict(panel.summary_values(proposal, rows), assigned_rows=len(rows), committed_rows=len(rows))
