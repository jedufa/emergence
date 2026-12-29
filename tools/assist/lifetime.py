"""Operator entry for the individual Duet food-feedback investigation."""
import os
from pathlib import Path
import subprocess

from . import ROOT
from .diagnose import _regular


def _reader(root):
    if root.is_symlink() or not root.is_dir() or (root/"review").is_symlink():
        raise ValueError("expected an intact lifetime case directory")

    def read(name):
        limit = 16 * 1024 * 1024
        with _regular(root/name) as stream:
            data = stream.read(limit+1)
        if len(data) > limit:
            raise ValueError(f"oversized case file {name}")
        return data

    return read


def lifetime(args):
    from examples.research.duet.autopilot.lifetime.threshold import investigator
    if args.audit and args.out or args.expect and not args.audit:
        raise ValueError("audit is read-only and --expect applies only to audit")
    if args.stock and not args.history or args.case is not None and not args.demo:
        raise ValueError("use --stock with --history and --case with --demo")
    if args.demo and not args.out:
        raise ValueError("provide --out with a new directory for the CPU demonstration")
    if args.out:
        if args.out.resolve().is_relative_to(ROOT) or args.out.is_symlink():
            raise ValueError("use a new directory outside the checkout")
        args.out.mkdir(mode=0o700, exist_ok=False)
    try:
        if args.audit:
            return investigator.replay(_reader(args.audit), args.expect, args.full)
        if args.demo:
            os.nice(max(0, 19-os.nice(0)))
        kind = "history" if args.history else "controls" if args.controls else "demo"
        evidence = investigator.generate(kind, args.stock or "8", args.case, args.out)
        files, brief = investigator.build(evidence, args.full)
        if args.out:
            (args.out/"review").mkdir()
            # Complete a case only after every evidence and review file is in place.
            for path, data in files.items():
                with (args.out/path).open("xb") as stream:
                    stream.write(data)
            return investigator.replay(_reader(args.out), brief["receipt_sha256"], args.full)
        return brief
    except (OSError, ValueError, TypeError, KeyError, IndexError, AssertionError, RuntimeError,
            OverflowError, subprocess.SubprocessError) as exc:
        return dict(ok=False, validity="INVALID", verdict="INVALID", learning="UNASSESSED",
                    scheduled=False, execution_authority=False, reason=str(exc)[:320])


def register(modes):
    p = modes.add_parser("lifetime", help="review individual feedback and gathering on CPU")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", action="store_true", help="recount the checked-in living study")
    mode.add_argument("--controls", action="store_true", help="test the constructed and fixed thresholds")
    mode.add_argument("--demo", action="store_true", help="develop one registered CPU origin and assay its copies")
    mode.add_argument("--audit", type=Path, help="recompute an existing case offline without a native run")
    p.add_argument("--expect", metavar="SHA256", help="pin the expected receipt on audit")
    p.add_argument("--stock", choices=("8", "16", "32", "64", "abundant"), help="historical stock (default 8)")
    p.add_argument("--case", type=int, metavar="SEED", help="registered founder key (default first sampled)")
    p.add_argument("--out", type=Path, help="write a new case and offline desk outside the checkout")
    p.add_argument("--jobs", type=int, choices=(1,), default=1)
    p.set_defaults(handler=lifetime)
