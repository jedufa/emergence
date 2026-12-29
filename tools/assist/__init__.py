"""Portable, bounded research and engineering commands for a source checkout."""
import argparse
from collections.abc import Iterator
import csv
import json
import os
import time
from pathlib import Path
import sqlite3
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def parser():
    from . import diagnose, navigate, research, engineering, benchmark, tracks, memory, metrics, investigate, evaluation, power, d4
    cli = argparse.ArgumentParser(prog="eiel assist", description=__doc__)
    cli.add_argument("--full", action="store_true", help="expand optional detail where supported")
    cli.add_argument("--metrics-path", type=Path, default=os.environ.get(metrics.ENV) or None,
                     help="append command counters to a private absolute path outside the checkout")
    subs = cli.add_subparsers(dest="action", required=True)
    for module in (navigate, research, diagnose, engineering, benchmark, tracks, memory, metrics, investigate, evaluation, power, d4):
        module.register(subs)
    return cli


def encode(result):
    return json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def main(argv=None):
    args = parser().parse_args(argv)
    from . import metrics
    started, size, status, verified = time.perf_counter_ns(), 0, 2, False

    def emit(obj, error=False):
        nonlocal size
        line = encode(obj)
        size += len(line.encode("utf-8"))+1
        print(line, file=sys.stderr if error else sys.stdout, flush=True)

    try:
        if args.action == "metrics" and not args.metrics_path:
            raise ValueError("use --metrics-path or EIEL_ASSIST_METRICS")
        result = args.handler(args)
        if isinstance(result, Iterator):
            for event in result:
                emit(event)
            status = 0
        else:
            emit(result)
            status = 1 if result.get("ok") is False else 0
            verified = result.get("ok") is True or (args.action == "analyze"
                and bool(result.get("verification") or result.get("manifest_sha256")))
    except KeyboardInterrupt:
        status = 130
    except ModuleNotFoundError as exc:
        if exc.name != "examples" and not (exc.name or "").startswith("examples."):
            raise
        emit({"ok": False, "error": "SourceRequired",
              "detail": "Run this command from a complete Emergence source checkout."}, error=True)
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, OverflowError, csv.Error,
            sqlite3.Error, subprocess.SubprocessError) as exc:
        emit({"ok": False, "error": type(exc).__name__, "detail": str(exc)[:480]}, error=True)
    finally:
        if args.metrics_path and args.action != "metrics":
            try:
                metrics.record(args.metrics_path, args, started, size, status, verified)
            except (ValueError, TypeError, OSError, RuntimeError):
                # Never report a failed scientific run or retry a push due to telemetry.
                print("Warning: private metrics could not be recorded.", file=sys.stderr)
    return status
