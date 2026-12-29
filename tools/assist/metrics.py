"""Private per-command measurements. Never persist arguments, paths or responses."""
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import time

from . import ROOT, encode

ENV = "EIEL_ASSIST_METRICS"


def _file(path, writing):
    path = Path(path).expanduser()
    if not path.is_absolute() or path.is_symlink() or path.resolve().is_relative_to(ROOT):
        raise ValueError("use an absolute metrics path outside the checkout")
    flags = os.O_NOFOLLOW | os.O_NONBLOCK
    if writing:
        flags |= os.O_CREAT | os.O_RDWR | os.O_APPEND
    else:
        flags |= os.O_RDONLY
    fd = os.open(path, flags, 0o600)
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or info.st_nlink != 1 or info.st_mode & 0o077):
        os.close(fd)
        raise ValueError("expected private, single-link metrics file")
    return os.fdopen(fd, "a+b" if writing else "rb")


def _check(event):
    if (not isinstance(event, dict) or set(event) != {"action", "mode", "exit", "us", "bytes", "status"}
            or not isinstance(event["action"], str)
            or not re.fullmatch(r"d4|[a-z]+(?:\.[a-z]+)?", event["action"])
            or event["mode"] not in ("normal", "full", "brief", "delta", "follow")
            or event["status"] not in ("pass", "fail", "error", "interrupted", "observed")
            or any(type(event[k]) is not int or event[k] < 0 for k in ("bytes", "us", "exit"))):
        raise ValueError("invalid metrics record")
    return event


def _read_record(stream):
    def unique(items):
        record = dict(items)
        if len(record) != len(items):
            raise ValueError("duplicate metrics field")
        return record

    line = stream.readline(1024)
    if not line.endswith(b"\n"):
        raise ValueError("truncated metrics record")
    return _check(json.loads(line, object_pairs_hook=unique))


def _lock(stream, mode):
    until = time.monotonic()+0.3
    while True:
        try:
            fcntl.flock(stream, mode | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= until:
                raise
            time.sleep(.01)


def record(path, args, started, size, exit_code, verified):
    mode = next((name for name in ("full", "brief", "delta", "follow")
                 if getattr(args, name, False)), "normal")
    action = args.action
    if action in ("code", "release"):
        action += "." + args.operation
    if action == "investigate":
        action += "." + args.study
    status = {1: "fail", 2: "error", 130: "interrupted"}.get(exit_code, "pass" if verified else "observed")
    event = _check(dict(action=action, mode=mode, exit=exit_code,
                        us=(time.perf_counter_ns()-started)//1000, bytes=size, status=status))
    with _file(path, True) as out:
        _lock(out, fcntl.LOCK_EX)
        # Catch a mistaken target without appending to an unrelated private file.
        if os.fstat(out.fileno()).st_size:
            out.seek(0)
            _read_record(out)
            out.seek(-1, os.SEEK_END)
            if out.read(1) != b"\n":
                raise ValueError("incomplete metrics ledger")
        out.write((encode(event)+"\n").encode())
        out.flush()


def _totals(path):
    totals, groups = Counter(), {}
    with _file(path, False) as stream:
        _lock(stream, fcntl.LOCK_SH)
        end = os.fstat(stream.fileno()).st_size
        while stream.tell() < end:
            row = _read_record(stream)
            group = groups.setdefault(row["action"]+"/"+row["mode"], Counter())
            for counter in (totals, group):
                counter["calls"] += 1
                counter[row["status"]] += 1
                counter["bytes"] += row["bytes"]
                counter["us"] += row["us"]
    return totals, groups


def report(args):
    try:
        totals, groups = _totals(args.metrics_path)
    except (OSError, ValueError, TypeError, RuntimeError):
        raise ValueError("unreadable or invalid private metrics ledger") from None
    actual = None
    if args.session:
        from .benchmark import usage
        actual = usage(args.session)
    return dict(total=totals, by_command=groups, session=actual,
                scope="CLI response bytes and handler microseconds including waits. "
                      "Session counters cover the whole supplied session, without per-command attribution.")


def register(subparsers):
    p = subparsers.add_parser("metrics", help="summarize the private command log and optional whole-session counters")
    p.add_argument("--session", type=Path, help="local Codex JSONL session with cumulative usage")
    p.set_defaults(handler=report)
