"""Checked S2400 multi-world execution. Persistence belongs to campaign.py.

The CPU executable only supplies independent comparison rows. A failed
CUDA invocation cannot silently substitute CPU results into the campaign.
"""
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


def _builder():
    if __package__:
        from . import build
    else:
        import build
    return build


INPUT = "seed mode law intervention field prefix ticks".split()
COLUMNS = INPUT + (
    "dev_ticks dev_decisions dev_births dev_paid growths deletions point_changes "
    "up_attempts down_attempts eligible populated placed inherited lost entry_active "
    "width deep carriers marks removed active live_ticks decisions births paid altered "
    "joint packet_eligible switched changed loci copies mosaics native_mutations "
    "entry_hash final_hash"
).split()
HEADER = (",".join(COLUMNS) + "\n").encode("ascii")
MAX_WIDTH = 8192
SPOT_INTERVAL = 16384
UINT32 = 2**32 - 1
FREE_MIB = 768
HOT, COOL, STOP = 83, 75, 88


class OutOfMemory(RuntimeError):
    """Only CUDA allocation failure (exit 75) allows reducing batch size."""


@dataclass
class Session:
    gpu: Path
    cpu: Path
    metadata: dict
    total: int
    width: int = 0
    k: int = 0
    first: bool = True
    deadline: float | None = None

    def check_time(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("logical batch exceeded two hours")

    @property
    def uuid(self):
        return self.metadata["gpu"]["uuid"]


def source_id():
    return _builder().source_id()


def read_plan(path):
    """Keep ordered independent worlds, rejecting duplicated observations."""
    cases = []
    seen = set()
    horizon = None
    with path.open(encoding="ascii") as stream:
        for index, line in enumerate(stream, 1):
            values = line.split()
            if len(values) != len(INPUT) or not all(
                    v.isdecimal() and len(v) <= 10 for v in values):
                raise ValueError(f"plan line {index} must contain seven unsigned integers")
            seed, mode, law, action, field, prefix, ticks = map(int, values)
            if (max(seed, field) > UINT32 or mode > 2 or max(law, action) > 4
                    or not 1 <= prefix <= 57600 or not 1 <= ticks <= 14400):
                raise ValueError(f"case outside supported S2400 ranges on line {index}")
            if horizon and horizon != (prefix, ticks):
                raise ValueError(f"horizons must be uniform throughout the plan, line {index}")
            horizon = prefix, ticks
            case = f"{seed} {mode} {law} {action} {field} {prefix} {ticks}"
            if case in seen:
                raise ValueError(f"duplicate plan case on line {index}")
            seen.add(case)
            cases.append(case)
    if not cases:
        raise ValueError("empty plan")
    return cases


def _check(case, row, lane):
    """Check chain of custody and integer bounds independently of the executable."""
    fields = row.split(b",")
    if len(fields) != len(COLUMNS) or any(
            not v.isdigit() or len(v) > 20 or (len(v) > 1 and v.startswith(b"0"))
            for v in fields):
        raise ValueError(f"invalid numeric schema at lane {lane}")
    if b" ".join(fields[:len(INPUT)]) != case.encode("ascii"):
        raise ValueError(f"wrong input or reordered lane {lane}")
    r = dict(zip(COLUMNS, map(int, fields)))
    if max(r.values()) >= 2**64:
        raise ValueError(f"oversized value at lane {lane}")

    def check(ok, label):
        if not ok:
            raise ValueError(f"invalid {label} at lane {lane}, case {case}")

    entry = r["entry_active"]
    d, b = r["dev_decisions"], r["dev_births"]
    check(1 <= r["dev_ticks"] <= r["prefix"] and
          256 <= d <= 512*r["dev_ticks"] and b <= d and r["dev_paid"] <= d and
          entry <= min(512, 256+b), "development")
    check(r["growths"] <= r["up_attempts"] and r["deletions"] <= r["down_attempts"]
          and r["up_attempts"] + r["down_attempts"] <= 2*b and
          r["point_changes"] <= 180*b, "structural and point edits")
    check(r["populated"] <= r["eligible"] <= r["growths"] and
          r["populated"] <= r["placed"] <= 5*r["populated"] and
          r["inherited"] + r["lost"] <= 180*b, "duplication")
    check(3*r["deep"] <= r["width"] <= 6*entry and r["deep"] <= entry and
          r["carriers"] <= entry and r["carriers"] <= r["marks"] <= 180*r["carriers"]
          and r["marks"] <= r["inherited"] + r["placed"], "entry census")
    if not r["mode"]:
        check(not (r["placed"] or r["inherited"] or r["lost"]), "blank growth")
    action = r["intervention"]
    check(r["removed"] <= r["marks"] and
          (action != 1 or r["removed"] == r["marks"]) and
          (action in (1, 2, 3) or not r["removed"]), "withdrawal")
    c, n = r["decisions"], r["births"]
    check(bool(entry) == bool(r["live_ticks"]) and
          (not entry or r["dev_ticks"] == r["prefix"]) and
          r["live_ticks"] <= r["ticks"] and entry <= c <= 512*r["live_ticks"] and
          n <= c and r["paid"] <= c and r["active"] <= min(512, entry+n) and
          (not r["active"] or r["live_ticks"] == r["ticks"]), "challenge")
    check(r["altered"] <= c and (action == 4 or not r["altered"]), "reading intervention")
    check(r["joint"] <= 2*n and r["mosaics"] <= r["copies"] <= min(2*n, r["changed"])
          and r["changed"] <= r["switched"] <= r["packet_eligible"] <= 10*n and
          r["changed"] <= r["loci"] <= 20*r["changed"] and
          (r["law"] or not r["switched"]), "transmission")
    return r


def _validate(cases, payload):
    if not cases or len(payload) > len(HEADER) + 1024*len(cases):
        raise ValueError("invalid batch size")
    if not payload.startswith(HEADER) or not payload.endswith(b"\n"):
        raise ValueError("CSV header mismatch or unfinished result")
    rows = payload[len(HEADER):-1].split(b"\n")
    if len(rows) != len(cases):
        raise ValueError(f"expected {len(cases)} results, got {len(rows)}")
    return [_check(case, row, i) for i, (case, row) in enumerate(zip(cases, rows))]


def validate(cases, payload):
    _validate(cases, payload)


def world_ticks(payload):
    """Completed ticks of validated rows, excluding unexecuted tails."""
    a, b = COLUMNS.index("dev_ticks"), COLUMNS.index("live_ticks")
    return sum(int(row[a]) + int(row[b])
               for row in (line.split(b",") for line in payload.splitlines()[1:]))


def _device(identifier):
    cols = ("uuid", "name", "driver_version", "compute_cap", "memory.total",
            "memory.free", "temperature.gpu", "utilization.gpu")
    result = subprocess.run(
        ["nvidia-smi", "-i", str(identifier), "--query-gpu=" + ",".join(cols),
         "--format=csv,noheader,nounits"], capture_output=True, text=True,
        check=True, timeout=15)
    rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != len(cols):
        raise RuntimeError("expected exactly one GPU from nvidia-smi")
    info = dict(zip(cols, rows[0]))
    if (not re.fullmatch(r"GPU-[0-9a-fA-F-]+", info["uuid"])
            or not re.fullmatch(r"[1-9][0-9]?\.[0-9]", info["compute_cap"])):
        raise RuntimeError("cannot identify physical GPU UUID and compute capability")
    for key in ("memory.total", "memory.free", "temperature.gpu"):
        info[key] = int(info[key])
    return info


def _select(device):
    """Select a physical nvidia-smi index while respecting inherited visibility."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return _device(device if device is not None else 0)
    selected = None if device is None else _device(device)
    for token in mask.split(","):
        token = token.strip()
        if not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", token):
            break  # An empty mask or a negative ordinal can hide later devices.
        visible = _device(token)
        if selected is None or visible["uuid"] == selected["uuid"]:
            return visible
    raise RuntimeError("no selected physical GPU within CUDA_VISIBLE_DEVICES")


def _sample(session, before=False):
    """Do not modify clocks. Stop before accepting work from a changed or hot device."""
    deadline = time.monotonic() + 300
    cooling = False
    while True:
        session.check_time()
        sample = _device(session.uuid)
        if sample["uuid"] != session.uuid:
            raise RuntimeError("physical CUDA device identity changed")
        temperature = sample["temperature.gpu"]
        if temperature >= STOP:
            raise RuntimeError(f"GPU reached {temperature} C, check cooling before resuming")
        if not before or (temperature <= COOL if cooling else temperature < HOT):
            return sample
        if time.monotonic() >= deadline:
            raise RuntimeError("GPU did not cool within five minutes, check cooling before resuming")
        cooling = True
        time.sleep(10)


def _execute(session, cases, k=None):
    """Execute one checked, bounded request. The CPU has no K argument."""
    if not 1 <= len(cases) <= MAX_WIDTH:
        raise ValueError("invalid lane count")
    session.check_time()
    request = ("\n".join(cases) + "\n").encode("ascii")
    gpu = k is not None
    command = [session.gpu, "--k", str(k)] if gpu else [session.cpu]
    sample = _sample(session, before=True) if gpu else None
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=session.uuid)
    start = time.monotonic()
    timeout = 3600 if gpu else 600
    original = request
    output = err = b""
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, env=env) as process:
            try:
                while True:
                    now = time.monotonic()
                    left = timeout - (now - start)
                    if session.deadline is not None:
                        session.check_time()
                        left = min(left, session.deadline - now)
                    if left <= 0:
                        raise TimeoutError(f"{command[0].name} exceeded {timeout} seconds")
                    try:
                        output, err = process.communicate(request, timeout=min(10, left))
                        break
                    except subprocess.TimeoutExpired as pending:
                        output, err = pending.stdout or b"", pending.stderr or b""
                        request = None
                        if gpu:
                            sample = _sample(session)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        elapsed = time.monotonic() - start
        if process.returncode:
            error = OutOfMemory if gpu and process.returncode == 75 else RuntimeError
            raise error(f"{command[0].name} exited {process.returncode} " +
                        err.decode(errors="replace")[-2000:])
        result = HEADER + output.replace(b" ", b",")
        rows = _validate(cases, result)
        return result, rows, elapsed, sample
    except OutOfMemory:
        raise
    except Exception:
        # Keep diagnostic streams outside the published result tree.
        work = command[0].parent
        (work / "failed-command.txt").write_text(" ".join(map(str, command)) + "\n")
        (work / "failed-input.txt").write_bytes(original)
        (work / "failed-stdout.txt").write_bytes(output)
        (work / "failed-stderr.txt").write_bytes(err)
        raise


def _match(session, case, actual, expected):
    if actual != expected:
        with (session.gpu.parent / "mismatch.csv").open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["engine", *COLUMNS])
            for name, row in (("GPU", actual), ("CPU", expected)):
                out.writerow([name, *(row[key] for key in COLUMNS)])
        diffs = ", ".join(f"{key} GPU={actual[key]} CPU={expected[key]}"
                          for key in COLUMNS if actual[key] != expected[key])
        raise ValueError(f"GPU/CPU mismatch for {case} on {diffs}")


# Published origins with known early copies and eventual extinctions.
# These repeated controls never enter a campaign result.
def _controls(prefix, ticks):
    return [f"{seed} {mode} {law} {action} {field} {prefix} {ticks}"
            for seed, mode, law, action, field in (
                (3950000034, 0, 0, 0, 3950000034),
                (3957669562, 1, 0, 4, 3957669562),
                (3956012164, 1, 2, 1, 4019921796),
                (3957458325, 2, 1, 2, 3957458325),
                (3956792116, 1, 3, 3, 3956792116),
                (3956548381, 2, 4, 0, 4019921796),
                (3957669562, 0, 2, 0, 4019921796),
            )]


def _tune(session, maximum):
    """Measure complete executable invocations, checking every lane against CPU."""
    short, long = _controls(513, 131), _controls(2417, 257)
    expected = {}
    for controls in (short, long):
        _, rows, _, _ = _execute(session, controls)
        expected.update(zip(controls, rows))
    for name in ("dev_births", "dev_paid", "growths", "placed", "inherited", "births"):
        if not any(expected[c][name] for c in long):
            raise ValueError(f"CPU startup controls failed to exercise {name}")
    timings = session.metadata["tuning"]

    def bench(cases, k, stage):
        payload, rows, seconds, _ = _execute(session, cases, k)
        for case, row in zip(cases, rows):
            _match(session, case, row, expected[case])
        ticks = world_ticks(payload)
        timing = dict(stage=stage, width=len(cases), k=k, seconds=seconds, world_ticks=ticks,
                      world_ticks_per_second=ticks / max(seconds, 1e-6))
        timings.append(timing)
        return timing

    # Check odd horizons across the S2400 transition at different launch sizes.
    for controls, k in ((short, 1), (long[::-1], 32)):
        offset = 0
        while offset < len(controls):
            width = min(maximum, len(controls) - offset)
            try:
                bench(controls[offset:offset+width], k, "parity")
                offset += width
            except OutOfMemory:
                if width == 1:
                    raise
                maximum = width // 2

    def repeat(controls, width, offset):
        return [controls[(offset-i) % len(controls)] for i in range(width)]

    trials = []
    widths = {min(maximum, n) for n in (128, 512, 1024, 2048, 4096, MAX_WIDTH)}
    for width in sorted(widths):
        try:
            for k in (8, 32):
                trials.append(bench(repeat(short, width, k), k, "screen"))
        except OutOfMemory:
            timings.append(dict(stage="oom", width=width, k=k))
            while not trials and width > 1:
                width //= 2
                try:
                    trials.append(bench(repeat(short, width, k), k, "smaller"))
                except OutOfMemory:
                    timings.append(dict(stage="oom", width=width, k=k))
            break
    leaders = sorted(trials, key=lambda x: -x["world_ticks_per_second"])
    confirmed = []
    for trial in leaders:
        width, k = trial["width"], trial["k"]
        try:
            confirmed.append(bench(repeat(long, width, 13), k, "confirm"))
        except OutOfMemory:
            timings.append(dict(stage="oom", width=width, k=k))
        if len(confirmed) == 2:
            break
    if not confirmed:
        raise OutOfMemory("no calibration batch fits")
    best = max(confirmed, key=lambda x: x["world_ticks_per_second"])
    session.width, session.k = best["width"], best["k"]
    session.metadata.update(width=session.width, k=session.k,
                            tuned_world_ticks_per_second=best["world_ticks_per_second"])


def _historical_controls():
    # Selected after observing the CPU outcomes. These are engineering checks.
    # The short timing panel alone has no agents with depth >= 3 at the fork.
    path = Path(__file__).with_name("archive.json")
    archive = json.loads(path.read_bytes())
    wanted = [(3957669562, 1, 0, i, 3957669562, 57600, 14400) for i in (2, 3, 4)]
    wanted.append((3863005896, 0, 3, 0, 3863005896, 57600, 14400))
    controls = {}
    for case in wanted:
        record, = (r for r in archive["results"] if tuple(r["case"]) == case)
        line = record["row"].encode("ascii")
        if not record["passed"] or hashlib.sha256(line).hexdigest() != record["row_sha256"]:
            raise ValueError("invalid historical CPU evidence")
        key = " ".join(map(str, case))
        controls[key] = _check(key, line.replace(b" ", b","), len(controls))
    return controls


def _check_history(session):
    expected = _historical_controls()
    cases = list(expected)
    # Use the selected K. Subdivide only to respect a small device or user cap.
    log = []
    for start in range(0, len(cases), session.width):
        part = cases[start:start+session.width]
        result, rows, seconds, _ = _execute(session, part, session.k)
        for case, row in zip(part, rows):
            _match(session, case, row, expected[case])
        log.append(dict(cases=part, sha256=hashlib.sha256(result).hexdigest(), seconds=seconds))
    session.metadata["archive_checks"] = log


def prepare(work, device, max_width, cases):
    if not cases or (device is not None and device < 0) or not 1 <= max_width <= MAX_WIDTH:
        raise ValueError("invalid campaign device, plan or width")
    gpu = _select(device)
    arch = "sm_" + gpu["compute_cap"].replace(".", "")
    runner, cpu = _builder().build(work, arch)
    metadata = dict(
        gpu=gpu, arch=arch, tuning=[], max_width=max_width,
        ticks_per_world=sum(map(int, cases[0].split()[-2:])),
        binaries={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (runner, cpu)},
    )
    session = Session(runner, cpu, metadata, len(cases))
    available = _sample(session, before=True)["memory.free"] - FREE_MIB
    if available < 1:
        raise OutOfMemory("insufficient free VRAM after reserve")
    _tune(session, min(max_width, len(cases), available))
    _check_history(session)
    return session, metadata


def run_batch(session, cases, start):
    """Complete an ordered chunk. Subdivide only on an explicit CUDA OOM."""
    if start < 0 or not 1 <= len(cases) <= session.metadata["width"] or start + len(cases) > session.total:
        raise ValueError("invalid production batch")
    began = time.monotonic()
    session.deadline = began + 7200
    rows = []
    payload = bytearray(HEADER)
    attempts = []
    while len(rows) < len(cases):
        part = cases[len(rows):len(rows)+session.width]
        try:
            result, checked, seconds, sample = _execute(session, part, session.k)
        except OutOfMemory:
            if len(part) == 1:
                raise
            attempts.append(dict(width=len(part), oom=True))
            session.width = len(part) // 2
            continue
        attempts.append(dict(width=len(part), seconds=seconds))
        rows.extend(checked)
        payload.extend(result[len(HEADER):])

    spot = None
    end = start + len(cases)
    if session.first or end == session.total or start // SPOT_INTERVAL != end // SPOT_INTERVAL:
        # Prefer a trajectory that reached the freeze if one did. Rotate hits.
        targets = [i for i, row in enumerate(rows) if row["entry_active"]] or range(len(rows))
        i = targets[(start // SPOT_INTERVAL * 67 + 5) % len(targets)]
        _, oracle, _, _ = _execute(session, [cases[i]])
        _match(session, cases[i], rows[i], oracle[0])
        spot = start + i
    session.check_time()
    session.first = False
    session.metadata["last_batch"] = dict(
        world_ticks=world_ticks(payload), elapsed_s=time.monotonic() - began,
        cpu_spot=spot, gpu_sample=sample, calls=attempts)
    return bytes(payload)
