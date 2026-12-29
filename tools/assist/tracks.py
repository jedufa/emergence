"""Peer CPU/GPU research status, without dispatch or backend substitution."""
import csv
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from . import ROOT, diagnose, encode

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


def _branches(root, identity):
    """Count complete canonical branch sets. Do not emit partial science results."""
    from examples.research.duet.experience.duplication.delay.matched.balance import audit as balance
    from examples.research.duet.experience.duplication.delay.matched.readings import audit as readings
    inputs = identity.get("inputs")
    if not isinstance(inputs,dict):
        raise ValueError("missing replay input receipts")
    if set(inputs)=={"intake","silent"}:
        from examples.research.duet.experience.duplication.delay.matched.switch import audit as switch
        module, name = switch, "switch"
        if identity != switch.run.identity():
            raise ValueError("unrecognized switch study")
        parents = switch.run.parents()
    elif "panel" in inputs:
        module, name = balance, "balance"
        if identity != balance.study.identity():
            raise ValueError("unrecognized balance study")
        parents = balance.study.parents()
    else:
        module, name = readings, "readings"
        if identity != readings.run.identity():
            raise ValueError("unrecognized readings study")
        parents = readings.run.cases()
    if name=="switch":
        by_seed = {f"{r['seed']}-{arm}":(arm,r) for arm,r in parents}
    else:
        by_seed = {str(r["seed"]):r for r in parents}
    counts = dict(main=0,alt=0)
    for mode in counts:
        path = root/("work-"+mode)
        if path.is_symlink():
            raise ValueError("invalid study directory")
        if not path.exists():
            continue
        for folder in path.iterdir():
            if folder.name not in by_seed or folder.is_symlink() or not folder.is_dir():
                raise ValueError("invalid challenge directory")
            receipt = folder/"branches.csv"
            if receipt.is_symlink():
                raise ValueError("invalid challenge receipt")
            if receipt.exists():
                if not receipt.is_file():
                    raise ValueError("invalid challenge receipt")
                module.read(receipt,[by_seed[folder.name]])
                counts[mode] += 1
    busy = diagnose._busy(root)
    tables = all((root/(mode+".csv")).is_file() for mode in counts)
    sealed = tables and all(n == len(parents) for n in counts.values())
    return dict(adapter=name,
                progress=dict(unit="CPU histories per build", total=len(parents), **counts),
                native=dict(writer_lock=busy, interrupted=not busy and not sealed, tables=tables),
                next="Audit both builds before inspecting outcomes. Fields are dependent.")


def _receipts(path, keys, controls, source=None):
    """Count sealed CPU receipts without projecting survival or treatment effects."""
    from examples.research.duet.experience.duplication.delay.matched import study
    names = {"-".join(map(str, key)): key for key in [*keys, *controls]}
    finished, errors = set(), 0
    if path.is_symlink():
        raise ValueError("invalid study directory")
    if not path.exists():
        return 0, 0
    if source is not None:
        with diagnose._regular(path/"source.sha256") as stream:
            if stream.read(66)!=(source+"\n").encode():
                raise ValueError("invalid source receipt")
    for folder in path.iterdir():
        if source is not None and folder.name in ("source.sha256","source.sha256.tmp"):
            continue
        if folder.name not in names or folder.is_symlink() or not folder.is_dir():
            raise ValueError("invalid case directory")
        key = names[folder.name]
        errors += (folder/"attempts.log").exists() or any(folder.glob("fail*.txt"))
        files = list(folder.glob("*.csv"))
        if files:
            if (len(files) != 1 or files[0].is_symlink() or not files[0].is_file()
                    or files[0].stem != study.digest(files[0])):
                raise ValueError("ambiguous or changed case receipt")
            study.checked_table(files[0], [key])
            if key not in controls:
                finished.add(key)
    return len(finished), errors


def _signal(root, identity):
    from examples.research.duet.experience.duplication.delay.matched.signal import run
    if identity!=run.identity():
        raise ValueError("unrecognized signal study")
    controls = run.controls()
    keys = list(run.assignments())
    errors = 0
    counts = {}
    for mode in run.study.MODES:
        for arm in run.ARMS:
            name = arm+"-"+mode
            historical = [run.study.key(r) for r in controls[arm]]
            counts[name],issues = _receipts(root/("work-"+name),keys,historical,identity["sources"][name])
            errors += issues
    busy = diagnose._busy(root)
    tables = all((root/(name+".csv")).is_file() for name in counts)
    sealed = tables and all(n == len(keys) for n in counts.values())
    return dict(adapter="signal",
                progress=dict(unit="CPU assignments per build", total=len(keys)*len(run.ARMS),
                              **{mode:sum(counts[arm+"-"+mode] for arm in run.ARMS) for mode in run.study.MODES}),
                native=dict(writer_lock=busy, interrupted=not busy and not sealed,
                            prior_errors=errors, tables=tables),
                next="Audit both builds before inspecting outcomes. Count each founder once.")


def _delay(root):
    from examples.research.duet.experience.duplication.delay.matched import study
    identity = diagnose._read(root/"identity.json")
    if "gpu_exclusions" in identity:
        return _signal(root,identity)
    if "registration" in identity:
        return _branches(root, identity)
    if identity != study.identity():
        raise ValueError("unrecognized matched study")
    keys = list(study.assignments())
    counts = {mode:_receipts(root/("work-"+mode),keys,study.native.CONTROLS) for mode in study.MODES}
    completed, total = counts["main"][0], len(keys)
    errors = sum(n for _,n in counts.values())
    busy = diagnose._busy(root)
    sealed = all((root/(mode+".csv")).is_file() for mode in study.MODES) and completed == total
    detail = dict(writer_lock=busy, prior_errors=errors, interrupted=not busy and not sealed,
                  main_table=(root/"main.csv").is_file(), alternate_table=(root/"alt.csv").is_file())
    progress = dict(unit="matched CPU assignments", completed=completed, total=total)
    return dict(adapter="delay", progress=progress, native=detail,
                next="Audit both builds after completion. Keep all assigned founders.")


def _forecast(root):
    """Count complete native row outputs without inferring worker liveness."""
    from examples.research.duet.experience.duplication.delay.matched.routes import forecast
    source = forecast.signal.DATA
    if diagnose._read(root/"forecast-inputs.json")!=forecast.identity(source):
        raise ValueError("unrecognized forecast")
    entrants = {str(p["seed"]): p for p in forecast.ordered(source) if p["active"]}
    counts = dict(main=0,alt=0)
    for mode in counts:
        path = root/("work-"+mode)
        if path.is_symlink():
            raise ValueError("invalid study directory")
        if not path.exists():
            continue
        for child in path.iterdir():
            if child.name not in entrants or child.is_symlink() or not child.is_dir():
                raise ValueError("invalid replay directory")
            try:
                with diagnose._regular(child/"out") as stream:
                    data = stream.read(4097)
            except FileNotFoundError:
                continue
            if len(data)>4096:
                raise ValueError("excess replay output")
            if data.endswith(b"\n"):
                row = entrants[child.name]
                expected = [row["seed"], *(row[k] for k in forecast.run.a.HEADER
                            if k not in forecast.run.a.IDS and k not in forecast.run.a.HASHES)]
                if data!=(",".join(map(str,expected))+"\n").encode():
                    raise ValueError("replay counter drift")
                counts[mode] += 1
    tables = all((root/f).is_file() for f in ("forecast.csv","forecast.json"))
    return dict(adapter="forecast",progress=dict(unit="native rows per build",total=len(entrants),**counts),
                native=dict(tables=tables,writer_lock=None),
                next="No writer lock. Check the operator log for interruptions. Audit both builds and snapshots.")


def _d4(root):
    from types import SimpleNamespace
    from examples.research.duet.d4 import campaign
    status = campaign.command(SimpleNamespace(operation="status", work=root))
    # D4 locks the directory itself. A stopped operator can also be between batches.
    try:
        with campaign.lock(root, False):
            busy = False
    except ValueError:
        busy = True
    return dict(adapter="d4", progress=dict(unit="D4 CPU worlds", completed=status["complete"],
                                          total=status["assignments"]),
                native=dict(plan_sha256=status["plan_sha256"], joined=status["joined"],
                            stop_requested=status["stop_requested"], writer_lock=busy),
                next="Directory counts only. Use assist d4 audit to verify the retained evidence.")


def _cpu(root, full):
    markers = (("consult", "manager.sqlite"), ("birth", "plan.json"),
               ("paired", "campaign.json"), ("series", "series.json"), ("delay", "identity.json"),
               ("forecast", "forecast-inputs.json"))
    kinds = [kind for kind, marker in markers if (root / marker).is_file()]
    if len(kinds) != 1:
        raise ValueError("expected exactly one supported CPU campaign marker")
    kind = kinds[0]
    if kind == "birth" and (root/"model.json").is_file() and (root/"reservation").is_dir():
        return _d4(root)
    if kind == "delay":
        return _delay(root)
    if kind == "forecast":
        return _forecast(root)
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
    if (root/"identity.json").exists() and not (root/"status.json").exists():
        raise ValueError("expected GPU status, not a CPU study lock")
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
        observation = dict(entry, availability="reported", root=str(root), **data)
        # A non-finite value or malformed text on one route must not prevent
        # serialization of a healthy peer, including in expanded native views.
        encode(observation).encode("utf-8")
        return observation
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError,
            ModuleNotFoundError, csv.Error, sqlite3.Error,
            subprocess.SubprocessError) as exc:
        return dict(entry, availability="unavailable", error=type(exc).__name__,
                    next="Inspect this route locally; the other track is independent.")


def report(cpu=(), gpu=(), full=False):
    tracks = {backend: [_entry(backend, root, full) for root in (roots or [None])]
              for backend, roots in (("cpu", cpu), ("gpu", gpu))}
    return dict(schema="emergence.research-tracks.v1", tracks=tracks,
                scope="Read-only local status; no dispatch, provider calls, audit or backend substitution.")


def _command(args):
    result = report(args.cpu, args.gpu, args.full)
    if not args.since:
        return result
    old = diagnose._read(args.since)
    if old.get("schema") != result["schema"] or "tracks" not in old:
        raise ValueError("use a complete tracks snapshot for --since")

    def comparable(obj):
        # Ignore elapsed age only. Keep state, alerts, raw counts and both identities.
        if isinstance(obj, dict):
            return {k: comparable(v) for k,v in obj.items() if k not in ("age_seconds", "as_of", "since")}
        if isinstance(obj, list):
            return [comparable(v) for v in obj]
        return obj

    same = comparable(old["tracks"]) == comparable(result["tracks"])
    def alerting(entry):
        info = entry.get("native", {})
        return (entry["availability"] == "unavailable" or info.get("failures") or info.get("prior_errors")
                or info.get("interrupted") or info.get("more") or diagnose.alerts(info))

    alert = any(alerting(entry) for entries in result["tracks"].values() for entry in entries)
    if same and not (alert or args.full):
        return {"changed": False}
    return dict(result, changed=not same)


def register(subparsers):
    p = subparsers.add_parser("tracks", help="read CPU and GPU peer campaign status together")
    p.add_argument("--cpu", action="append", type=Path, default=[], help="CPU campaign root (repeatable)")
    p.add_argument("--gpu", action="append", type=Path, default=[], help="GPU campaign root (repeatable)")
    p.add_argument("--since", type=Path, help="compare a prior full status snapshot, retain alerts")
    p.set_defaults(handler=_command)
