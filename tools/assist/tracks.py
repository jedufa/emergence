"""Peer CPU/GPU research status, without dispatch or backend substitution."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from . import ROOT, diagnose

AUTOPILOT = ROOT / "examples/research/duet/autopilot"


def _native(root, command):
    proc = subprocess.run([sys.executable, "-BS", *command, "status", str(root)],
                          cwd=AUTOPILOT, capture_output=True, text=True, timeout=30)
    if proc.returncode:
        raise ValueError(f"native status failed (exit {proc.returncode}); inspect locally")
    result = json.loads(proc.stdout)
    if not isinstance(result, dict):
        raise ValueError("native status must be an object")
    return result


def _cpu(root, full):
    markers = (("consult", "manager.sqlite"), ("birth", "plan.json"),
               ("paired", "campaign.json"), ("series", "series.json"))
    kinds = [kind for kind, marker in markers if (root / marker).is_file()]
    if len(kinds) != 1:
        raise ValueError("expected exactly one supported CPU campaign marker")
    kind = kinds[0]
    if kind == "consult":
        detail = diagnose.consultation(root, 0, full)
        progress = {"unit": "supervisor runs", "by_state": detail["runs"]}
        next_step = detail["next"]
    else:
        command = {"birth": ["pilot.py"], "paired": ["campaign.py"],
                   "series": ["-m", "series"]}[kind]
        detail = _native(root, command)
        if kind == "birth":
            progress = dict(unit="founder surveys", completed=detail["surveyed"],
                            total=detail["planned"], phase=detail["phase"],
                            completed_origins=detail["completed_origins"])
        elif kind == "paired":
            progress = dict(unit="founder surveys per panel",
                            panels={tag: {k: panel[k] for k in ("saved", "starts", "complete")
                                          if k in panel} for tag, panel in detail.items()})
        else:
            progress = dict(unit="campaign pairs with reported receipts",
                            completed=sum(p["receipt_present"] for p in detail["pairs"]),
                            total=len(detail["pairs"]))
        next_step = "Inspect native status and audit retained evidence before inference."
    return dict(adapter=kind, progress=progress, next=next_step, native=detail)


def _gpu(root):
    # Accept a native campaign or its known launcher root, never guess between runs.
    candidates = [p for p in (root, root/"durable/overnight", root/"durable/vector4/run")
                  if (p/"status.json").is_file() or (p/".lock").is_file()]
    if len(candidates) != 1:
        raise ValueError("expected one GPU campaign; specify the native run root if ambiguous")
    detail = diagnose.watch(candidates[0])
    worker = detail["worker"] or detail["outer"]
    progress = dict(unit="assignments in current worker",
                    **{k: worker[k] for k in ("completed", "total", "in_flight",
                                              "world_ticks", "physical_world_ticks") if k in worker})
    return dict(adapter=detail["kind"], progress=progress, next=detail["next"], native=detail)


def _entry(backend, root, full):
    entry = dict(backend=backend, priority="peer", evidence="reported, not independently audited")
    if root is None:
        return dict(entry, availability="not-configured", next="Supply a local campaign root if available.")
    try:
        root = root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError("campaign root must be a directory")
        data = _cpu(root, full) if backend == "cpu" else _gpu(root)
        # Native fields retain their route-specific meaning. Do not equate reported
        # CPU study counts and GPU assignment counts or infer liveness from receipts.
        return dict(entry, availability="reported", root=str(root), **data)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error,
            subprocess.SubprocessError) as exc:
        return dict(entry, availability="unavailable", error=type(exc).__name__,
                    next="Inspect this route locally; the other track is independent.")


def report(cpu=(), gpu=(), full=False):
    tracks = {backend: [_entry(backend, root, full) for root in (roots or [None])]
              for backend, roots in (("cpu", cpu), ("gpu", gpu))}
    return dict(schema="emergence.research-tracks.v1", tracks=tracks,
                scope="Read-only local status; no dispatch, provider calls, audit or backend substitution.")


def register(subparsers):
    p = subparsers.add_parser("tracks", help="read CPU and GPU peer campaign status together")
    p.add_argument("--cpu", action="append", type=Path, default=[], help="CPU campaign root (repeatable)")
    p.add_argument("--gpu", action="append", type=Path, default=[], help="GPU campaign root (repeatable)")
    p.set_defaults(handler=lambda args: report(args.cpu, args.gpu, args.full))
