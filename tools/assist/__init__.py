"""Portable, bounded research and engineering commands for a source checkout."""
import argparse
from collections.abc import Iterator
import csv
import json
from pathlib import Path
import sqlite3
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def parser():
    from . import diagnose, navigate, research, engineering, benchmark, tracks
    cli = argparse.ArgumentParser(prog="eiel assist", description=__doc__)
    cli.add_argument("--full", action="store_true", help="expand optional detail where supported")
    subs = cli.add_subparsers(dest="action", required=True)
    for module in (navigate, research, diagnose, engineering, benchmark, tracks):
        module.register(subs)
    return cli


def encode(result):
    return json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = args.handler(args)
        if isinstance(result, Iterator):
            for event in result:
                print(encode(event), flush=True)
            return 0
        print(encode(result))
        return 1 if result.get("ok") is False else 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, csv.Error,
            sqlite3.Error, subprocess.SubprocessError) as exc:
        print(encode({"ok": False, "error": type(exc).__name__, "detail": str(exc)[:480]}),
              file=sys.stderr)
        return 2
