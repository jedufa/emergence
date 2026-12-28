"""Read-only Duet outcome comparisons and campaign status changes."""
from collections import Counter
from contextlib import closing, contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
import time

from . import encode


def _index(db, path, side, expected=None):
    """Use a disk-backed temporary table for unordered or large comparisons."""
    from examples.research.duet.experience.cuda import backend
    with path.open(newline="", encoding="utf-8-sig") as src:
        reader = csv.reader(src, strict=True)
        header = next(reader, [])
        if expected is not None and header != expected:
            raise ValueError("CSV headers differ")
        paired = side is None
        if paired:
            if header != ["engine", *backend.COLUMNS]:
                raise ValueError("supply two CSVs or one backend mismatch.csv")
            header = header[1:]
        endpoint = header == backend.COLUMNS
        if not all(0 < len(k) <= 128 for k in header):
            raise ValueError("CSV column names must be nonempty and at most 128 characters each")
        trace_ids = ["tick", *(k for k in backend.INPUT if k in header), "agent"]
        if not endpoint and (not {"seed", "tick", "agent"} <= set(header)
                             or len(set(header)) != len(header) or "" in header
                             or len(header) == len(trace_ids)):
            raise ValueError("need Duet endpoint columns or seed,tick,agent and observations")
        ids = backend.INPUT if endpoint else trace_ids
        counts = Counter()
        for row in reader:
            if paired:
                if not row or row[0] not in ("GPU", "reference"):
                    raise ValueError("bad mismatch.csv engine")
                side = int(row.pop(0) == "GPU")
            if len(row) != len(header) or "" in row:
                raise ValueError(f"{path.name}:{reader.line_num}: incomplete CSV row")
            r = dict(zip(header, row))
            for k in (header if endpoint else ids):
                if not re.fullmatch(r"0|[1-9][0-9]{0,19}", r[k]) or int(r[k]) >= 2**64:
                    raise ValueError(f"{path.name}:{reader.line_num}: invalid {k}")
            if endpoint:
                seed, mode, law, action, field, prefix, ticks = (int(r[k]) for k in ids)
                if (max(seed, field) > backend.UINT32 or mode > 2 or max(law, action) > 4
                        or not 1 <= prefix <= 57600 or not 1 <= ticks <= 14400):
                    raise ValueError(f"{path.name}:{reader.line_num}: invalid Duet assignment")
            key = ",".join(f"{int(r[k]):020d}" for k in ids)
            try:
                db.execute("INSERT INTO obs VALUES(?,?,?,?)",
                           (key, side, reader.line_num, json.dumps(row, separators=(",", ":"))))
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"{path.name}:{reader.line_num}: duplicate observation") from exc
            counts[side] += 1
        if not counts or paired and counts != Counter({0: 1, 1: 1}):
            raise ValueError("expected nonempty CSV or one GPU/reference pair")
        return header, ids, counts


def _aligned(db, endpoint):
    # Stream each key at most once. Endpoint order follows the reference
    # input, while the trace key orders by earliest sampled tick, then world.
    query = """
        SELECT a.line,b.line,a.data,b.data,a.key
        FROM obs a LEFT JOIN obs b ON a.key=b.key AND b.side=1
        WHERE a.side=0
        UNION ALL
        SELECT NULL,b.line,NULL,b.data,b.key
        FROM obs b LEFT JOIN obs a ON b.key=a.key AND a.side=0
        WHERE b.side=1 AND a.key IS NULL
    """
    order = "1 ASC NULLS LAST, 2" if endpoint else "5"
    return db.execute(query+" ORDER BY "+order)


def compare(expected, actual=None, full=False):
    """Align CSV observations without treating endpoint rows as tick traces."""
    from examples.research.duet.experience.cuda import backend

    def display(value):
        return value if full or len(value) <= 120 else value[:120]+"…"

    db = sqlite3.connect("")  # automatically removed at close
    try:
        db.execute("CREATE TABLE obs(key TEXT,side INTEGER,line INTEGER,data TEXT,"
                   "PRIMARY KEY(key, side)) WITHOUT ROWID")
        header, ids, counts = _index(db, Path(expected), 0 if actual else None)
        if actual:
            counts.update(_index(db, Path(actual), 1, header)[2])
        endpoint = header == backend.COLUMNS
        tally, fields = Counter(), Counter()
        first, scope, shifted = None, None, None
        agents = []
        affected = energy_changes = cost_matches = 0
        for line_a, line_b, a, b, _ in _aligned(db, endpoint):
            if a is not None and b is not None and line_a != line_b and actual:
                tally["shifted"] += 1
                if endpoint and shifted is None:
                    shifted = dict(expected_line=line_a, actual_line=line_b,
                                   replay_case=" ".join(json.loads(a)[:len(ids)]))
            if a == b:
                continue
            left = dict(zip(header, json.loads(a))) if a else {}
            right = dict(zip(header, json.loads(b))) if b else {}
            category = "extra" if not a else "missing" if not b else "changed"
            tally[category] += 1
            diff = [k for k in header if left[k] != right[k]] if a and b else []
            fields.update(diff)
            key = {k: int((left or right)[k]) for k in ids}
            if first is None:
                first = dict(key=key, kind=category, expected_line=line_a, actual_line=line_b,
                             changes={k: [display(left[k]), display(right[k])]
                                      for k in (diff if full else diff[:4])})
                if endpoint:
                    first["replay_case"] = " ".join(str(key[k]) for k in ids)
                    first["recipe"] = "examples/research/duet/experience/cuda/README.md#reproducing-the-checks-without-a-gpu"
                else:
                    scope = {k: v for k, v in key.items() if k != "agent"}
            if not endpoint and all(key[k] == v for k, v in scope.items()):
                affected += 1
                if full or len(agents) < 8:
                    agents.append(key["agent"])
                if "energy" in diff and "terrain_cost" in left:
                    energy_changes += 1
                    try:
                        cost = int(left["terrain_cost"])
                        delta = int(right["energy"]) - int(left["energy"])
                    except ValueError:
                        continue
                    cost_matches += int(cost > 0 and left["terrain_cost"] == right["terrain_cost"]
                                        and delta == cost)
        mismatches = sum(tally[k] for k in ("extra", "missing", "changed"))
        result = dict(kind="endpoint" if endpoint else "trace", expected_rows=counts[0],
                      ok=not mismatches and not (endpoint and tally["shifted"]),
                      actual_rows=counts[1], same_observations=not mismatches, counts=dict(tally),
                      first=first, differing_fields=dict(fields.most_common(None if full else 8)),
                      scope="Supplied observations only. Coverage, model invariants and provenance unaudited.")
        if shifted is not None:
            result["first_shifted"] = shifted
        if first and endpoint:
            result["next"] = "Replay this assignment on both builds with tick tracing. Endpoints cannot locate the first divergent tick."
        elif endpoint and tally["shifted"]:
            result["next"] = "Identical keyed observations in different input order. Check batch assembly."
        elif first:
            result["first_observed_group"] = dict(affected_agents=affected, agents=agents)
            if energy_changes:
                result["terrain_check"] = dict(positive_cost_equals_energy_excess=cost_matches,
                                               energy_changes=energy_changes)
                if cost_matches == energy_changes:
                    result["next"] = "Inspect movement charging on the matched agents. This equality alone cannot establish cause."
                    owner = Path(backend.__file__).parent/"final/effects.cuh"
                    for i, line in enumerate(owner.read_text().splitlines(), 1):
                        if "kTerrainOffset" in line and "balance" in line:
                            result["candidate"] = f"examples/research/duet/experience/cuda/final/effects.cuh:{i}"
                            break
        return result
    except (csv.Error, sqlite3.Error) as exc:
        raise ValueError(f"CSV comparison failed: {exc}") from exc
    finally:
        db.close()


@contextmanager
def _regular(path):
    """A damaged or replaced monitor file must not block other campaigns."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"expected regular file at {path.name}")
        yield stream


def _read(path):
    def unique_fields(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError(f"duplicate JSON field in {path.name}")
        return obj

    with _regular(path) as stream:
        rec = json.load(stream, object_pairs_hook=unique_fields)
    if not isinstance(rec, dict):
        raise ValueError(f"expected JSON object in {path.name}")
    # Python's JSON parser also accepts NaN, infinity and lone surrogates.
    encode(rec).encode("utf-8")
    return rec


def _busy(folder):
    """Probe the existing Linux writer lock without creating a lock file."""
    import fcntl
    try:
        with _regular(folder/".lock") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                return False
            except BlockingIOError:
                return True
    except FileNotFoundError:
        return None


def _status(folder, now, stale_seconds):
    path = folder/"status.json"
    try:
        data = _read(path)
    except FileNotFoundError:
        data = {}
    busy = _busy(folder)
    state = data.get("state", "unreported")
    view = {k: data[k] for k in ("state", "wave", "stage", "completed", "total", "in_flight",
                                 "batches", "committed_rows", "complete_waves", "deadline",
                                 "world_ticks", "physical_world_ticks") if k in data}
    view.update(state=state, writer_lock=busy, stop_requested=(folder/"STOP").exists())
    if not isinstance(state, str) or not state.strip():
        raise ValueError("invalid state")
    for key in ("stage", "error"):
        if data.get(key) is not None and not isinstance(data[key], str):
            raise ValueError(f"invalid {key}")
    for key in ("completed", "total", "in_flight", "batches", "committed_rows",
                "complete_waves", "world_ticks", "physical_world_ticks", "wave"):
        if key in data and (type(data[key]) is not int or data[key] < 0):
            raise ValueError(f"invalid {key}")
    done, total, pending = data.get("completed"), data.get("total"), data.get("in_flight", 0)
    if total is not None and (done or 0) + pending > total:
        raise ValueError("reported work exceeds total")
    if state == "complete" and (pending or (done is not None and total is not None and done != total)):
        raise ValueError("inconsistent completed count")
    for key in ("updated", "deadline"):
        if data.get(key) is not None and (type(data[key]) not in (int,float) or not 0 <= data[key] < 2**63):
            raise ValueError(f"invalid {key} timestamp")
    if data.get("error"):
        view["error"] = str(data["error"])[:240]
    if data:
        updated = float(data["updated"]) if "updated" in data else path.stat().st_mtime
        if not math.isfinite(updated):
            raise ValueError("invalid heartbeat timestamp")
        view["age_seconds"] = int(now-updated)
        if state in ("checking", "running", "rehearsing") and now-updated > stale_seconds:
            view["stale"] = True
    if state in ("checking", "running", "rehearsing") and busy is False:
        view["interrupted"] = True
    return view


def watch(root, *, since=None, stale_seconds=300, full=False):
    """One read-only sample suitable for periodic polling and change filtering."""
    root = Path(root).resolve()
    if (root/"identity.json").exists() and not (root/"status.json").exists():
        raise ValueError("use tracks --cpu for a matched CPU study")
    if not root.is_dir() or not ((root/".lock").is_file() or (root/"status.json").is_file()):
        raise ValueError("no Duet campaign at this location")
    if stale_seconds <= 0:
        raise ValueError("stale-seconds must be positive")
    now = time.time()
    outer = _status(root, now, stale_seconds)
    wrapper = (root/"manifest.json").is_file()
    identity = hashlib.sha256(str(root).encode())
    metadata = root/("manifest.json" if wrapper else "inputs/manifest.json")
    if metadata.is_file():
        manifest = _read(metadata)
        if wrapper:
            # Rehearsal success fills these fields in the same campaign.
            for field in ("started", "deadline"):
                manifest.pop(field, None)
        identity.update(json.dumps(manifest, sort_keys=True).encode())
    child = None
    if wrapper and outer["state"] in ("running", "rehearsing"):
        if outer["state"] == "rehearsing":
            folder = root/"rehearsal/run"
        else:
            if type(outer.get("wave")) is not int or outer.get("stage") not in ("A14", "A28", "A57", "B", "C"):
                raise ValueError("invalid wave or stage")
            folder = root/f"wave-{outer['wave']:03d}"/outer["stage"]/"run"
        if not folder.resolve().is_relative_to(root):
            raise ValueError("worker path escapes campaign")
        child = _status(folder, now, stale_seconds)
        # The outer scheduler writes once per stage. The child owns batch progress.
        if child["state"] in ("running", "checking") or (
            child["state"] != "unreported" and child.get("age_seconds", 0) <= stale_seconds
        ):
            outer.pop("stale", None)
    worker = child or outer
    if any(v["state"] == "failed" or v.get("error") for v in (outer, worker)):
        advice = "Inspect saved failure and logs. Preserve this run and audit after the writer exits."
    elif outer.get("interrupted") or worker.get("interrupted"):
        advice = "Writer lock released during active state. Inspect logs and audit before resuming the same root."
    elif outer.get("stale") or worker.get("stale"):
        advice = "Heartbeat overdue. Check current batch and process before intervening."
    elif outer["stop_requested"] or worker["stop_requested"]:
        advice = "Stop marker present. Confirm writer exit before auditing."
    elif outer["writer_lock"] is None or worker["writer_lock"] is None:
        advice = "Writer state unavailable. Inspect the active worker."
    elif outer["writer_lock"]:
        advice = "Monitor next batch or stage."
    else:
        advice = "Check retained inputs and run the offline audit before using counts."
    sample = dict(kind="overnight" if wrapper else "production", campaign=identity.hexdigest(),
                  outer=outer, worker=child, next=advice, counts_source="reported, unaudited")
    stable = {k: {p: x for p, x in v.items() if p != "age_seconds"} if isinstance(v, dict) else v
              for k, v in sample.items()}
    sample["fingerprint"] = hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()
    if since is not None:
        previous = since if isinstance(since, dict) else _read(Path(since))
        if previous.get("campaign") != sample["campaign"] or "fingerprint" not in previous:
            raise ValueError("snapshot belongs to another or changed campaign")
        sample["changed"] = previous["fingerprint"] != sample["fingerprint"]
        if not sample["changed"] and not full and not alerts(sample):
            return {k: sample[k] for k in ("campaign", "fingerprint", "changed")}
    return sample


def follow(root, *, interval=10, duration=None, since=None, stale_seconds=300):
    """Emit existing alerts once, then changes. Timeouts only end observation."""
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("interval must be positive and finite")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("duration must be positive and finite")
    until = None if duration is None else time.monotonic() + duration
    previous = since
    initial = True
    while True:
        sample = watch(root, since=previous, stale_seconds=stale_seconds, full=True)
        if sample.get("changed", True) or (initial and alerts(sample)):
            yield sample
        initial = False
        outer = sample["outer"]
        if outer.get("interrupted") or outer["state"] in (
            "complete", "paused", "stopped", "failed", "budget-ended", "exited"
        ):
            return
        previous = sample
        remaining = interval if until is None else min(interval, until - time.monotonic())
        if remaining <= 0:
            return
        time.sleep(remaining)
        if until is not None and time.monotonic() >= until:
            return


def consultation(root, after, full):
    """Reuse the supervisor's read-only projection, including contrary findings."""
    from examples.research.duet.autopilot.consult.report import status

    path = root.resolve()/"manager.sqlite"
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected an existing local supervisor ledger")
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        try:
            report = status(db, after=after)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ValueError("invalid supervisor record") from exc
        # A first page can stay byte-identical while later events are appended.
        # Read the newest sequence in this transaction, never as the page cursor.
        latest = db.execute("SELECT coalesce(max(seq), 0) FROM events").fetchone()[0]
    if after > latest:
        raise ValueError("cursor past the latest supervisor event. Check the root and retry with --after 0")
    pagination = dict(latest_cursor=latest)
    if report["more"]:
        pagination["next_page"] = f"watch ROOT --after {report['cursor']}"
    if full:
        return dict(kind="consult", **pagination, **report)
    events = Counter(event["kind"] for event in report["events"])
    result = {k: report[k] for k in ("runs", "requests", "next", "failures", "last_audit",
                                     "cursor", "more", "comparison", "consultations")}
    result.update(kind="consult", **pagination, event_counts=dict(events), days=report["weekly"]["days"],
                  verdicts=report["weekly"]["verdicts"], latest_claims=report["latest_claims"][:2],
                  scope="Reported supervisor status. Check --full for event details and audit before inference.")
    return result


def attention(view):
    """Do not reduce repeated errors, stale workers or unavailable state to a quiet poll."""
    return bool(view and (view["state"] not in ("running", "checking", "rehearsing", "complete")
                          or any(view.get(k) for k in ("stale", "interrupted", "stop_requested", "error"))
                          or view["writer_lock"] is None))


def alerts(sample):
    return attention(sample.get("outer")) or attention(sample.get("worker"))


def _watch_command(args):
    if args.brief and (args.follow or args.full or not args.since):
        raise ValueError("brief monitoring requires --since and excludes --full and --follow")
    if (args.root/"manager.sqlite").exists() or args.after is not None:
        if (args.since or args.follow or args.interval != 10 or args.duration is not None
                or args.stale_seconds != 300):
            raise ValueError("use --after CURSOR to page supervisor events")
        return consultation(args.root, args.after or 0, args.full)

    opts = dict(since=args.since, stale_seconds=args.stale_seconds)
    if args.follow:
        return follow(args.root, interval=args.interval, duration=args.duration, **opts)
    if args.duration is not None or args.interval != 10:
        raise ValueError("use --follow with --duration or --interval")
    sample = watch(args.root, full=args.full or args.brief, **opts)
    if args.brief and not sample["changed"]:
        # Suppress only benign repeats. The caller retains the earlier full snapshot.
        if alerts(sample):
            return sample
        return {"changed": False}
    return sample


def _diagnose(args):
    result = compare(args.expected, args.actual, args.full)
    if not args.replay_cpu:
        return result
    from examples.research.duet.experience.cuda import backend, build
    if result["kind"] != "endpoint" or not result.get("first"):
        raise ValueError("CPU replay requires a differing Duet endpoint")
    folder = args.replay_cpu.resolve()
    if folder.is_relative_to(build.ROOT):
        raise ValueError("use a new reproduction folder outside the checkout")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    case = result["first"]["replay_case"]
    plan = folder/"plan.txt"
    plan.write_text(case+"\n")
    cases = backend.read_plan(plan)
    source = build.source_id()
    _, binary = build.build(folder/"bin")
    proc = subprocess.run([binary, "--archive", folder/"state"], input=plan.read_bytes(),
                          capture_output=True, timeout=600)
    (folder/"stdout.txt").write_bytes(proc.stdout)
    (folder/"stderr.txt").write_bytes(proc.stderr)
    if proc.returncode or len(proc.stdout.splitlines()) != 1 or source != build.source_id():
        raise ValueError("reference replay failed or source changed, inspect retained files")
    tokens = proc.stdout.split()
    output = backend.HEADER + b",".join(tokens) + b"\n"
    backend.validate(cases, output)
    (folder/"reference.csv").write_bytes(output)
    reference = dict(zip(backend.COLUMNS, (v.decode() for v in tokens)))
    differences = result["first"]["changes"]
    detail = dict(source=source, frames={name: hashlib.sha256((folder/name).read_bytes()).hexdigest()
                  for name in ("state.entry", "state.end", "reference.csv")},
                  observed={k: reference[k] for k in differences},
                  scope="One CPU replay at the recorded boundaries. No GPU or tick localization.")
    (folder/"replay.json").write_text(json.dumps(detail, sort_keys=True)+"\n")
    result["cpu_replay"] = detail
    return result


def register(subparsers):
    p = subparsers.add_parser("diagnose", help="compare two CSVs or inspect one Duet mismatch.csv")
    p.add_argument("expected", type=Path)
    p.add_argument("actual", nargs="?", type=Path)
    p.add_argument("--replay-cpu", type=Path, help="rebuild and replay the first differing endpoint in a new directory")
    p.set_defaults(handler=_diagnose)
    p = subparsers.add_parser("watch", help="sample Duet status, optionally comparing an earlier snapshot")
    p.add_argument("root", type=Path)
    p.add_argument("--after", type=int, help="read supervisor events after this cursor")
    p.add_argument("--brief", action="store_true", help="suppress benign unchanged details with --since")
    p.add_argument("--since", type=Path, help="previous watch JSON")
    p.add_argument("--stale-seconds", type=int, default=300)
    p.add_argument("--follow", action="store_true", help="emit initial alerts and changes until exit or interrupt")
    p.add_argument("--interval", type=float, default=10, help="seconds between samples with --follow")
    p.add_argument("--duration", type=float, help="optional observation deadline in seconds with --follow")
    p.set_defaults(handler=_watch_command)
