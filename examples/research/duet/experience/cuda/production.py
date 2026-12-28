"""Production entry point for the terrain-corrected Duet CUDA vector4 route.

The historical campaign, baseline builder and benchmark remain byte-identical.
This module reuses the established durable campaign controller and row validator.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import backend as reference
import build
import campaign
import mission
from final import bench

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path.home() / ".local/share/emergence/duet-vector4"
CAP_MIB = 2304
K = 64
SUPPORTED_ARCH = "sm_75"
FLAGS = bench.VARIANTS["vector4"]

# Expose the standard plan/CSV contract to the existing campaign controller.
read_plan = reference.read_plan
validate = reference.validate
world_ticks = reference.world_ticks


def source_id():
    """Bind the complete measured inventory and production orchestration."""
    inventory = bench.sources()
    return hashlib.sha256(campaign.encode(dict(measured=inventory,
        production=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        flags=FLAGS, arch=SUPPORTED_ARCH, cap=CAP_MIB, k=K))).hexdigest()


def binaries(work, arch):
    """Compile the unchanged baseline and the measured vector4 configuration."""
    if arch != SUPPORTED_ARCH:
        raise ValueError(f"vector4 promotion covers {SUPPORTED_ARCH}; use the established "
                         "campaign.py route on other architectures")
    snapshot = source_id()
    baseline, _ = build.build(work / "baseline", arch)
    nvcc = build.compiler()
    lib = nvcc.parents[1] / "lib"
    extra = ["-L" + str(lib)] if (lib / "libcudart_static.a").exists() else []
    folder = work / "vector4"
    folder.mkdir()
    target = folder / "duet-gpu"
    command = [nvcc, "-ccbin", os.getenv("CXX", "g++"), "-std=c++17", "-O3",
               "-arch=" + arch, "--extended-lambda", "--expt-relaxed-constexpr",
               "-Xcompiler=-fno-strict-aliasing", "-Xptxas=-v", *FLAGS,
               HERE / "final/runner.cu", baseline.parent / "host.o", *extra, "-o", target]
    with (work / "compile.log").open("w") as log:
        log.write((baseline.parent / "compile.log").read_text(errors="replace"))
        print(*command, file=log, flush=True)
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
    if source_id() != snapshot:
        raise RuntimeError("source changed during build")
    return baseline, target


@contextmanager
def invocation_environment(cap, stats):
    """Bind the cap and fresh statistics path for one single-worker invocation."""
    overrides = {"DUET_STREAM_BUDGET_MIB": str(cap), "DUET_STREAM_STATS": str(stats)}
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def execute(session, cases, k, cap=CAP_MIB):
    """Validate all output rows plus the independently reconstructed work and cap."""
    if hashlib.sha256(session.gpu.read_bytes()).hexdigest() != session.metadata["binaries"]["vector4"]:
        raise ValueError("vector4 binary changed during campaign")
    folder = Path(tempfile.mkdtemp(prefix="call-", dir=session.gpu.parent))
    with invocation_environment(cap, folder / "stream.json"):
        payload, rows, seconds, sample = reference._execute(session, cases, k)
    (folder / "cases.txt").write_text("\n".join(cases)+"\n", encoding="ascii")
    (folder / "results.csv").write_bytes(payload)
    logical, physical, peak = bench.accounting("vector4", rows, folder, cap, k)
    stats = json.loads((folder / "stream.json").read_bytes())
    # Persistent launch or batch receipts include these counters.
    record = dict(width=len(cases), k=k, budget_mib=cap, seconds=seconds,
                  world_ticks=logical, physical_ticks=physical, peak_explicit_bytes=peak,
                  output_sha256=hashlib.sha256(payload).hexdigest(), stream=stats)
    shutil.rmtree(folder)
    return payload, rows, record, sample


def compare_controls(baseline, session):
    """Fail before any production result if the fresh binary differs from its oracle."""
    checks = session.metadata["startup_checks"]
    if hashlib.sha256(baseline.gpu.read_bytes()).hexdigest() != session.metadata["binaries"]["baseline"]:
        raise ValueError("baseline binary changed during startup")
    short = reference._controls(2417, 257)
    short.extend(["3957669562 1 2 0 4019913137 2417 257", short[1]])
    one = ["3950000034 0 0 0 3950000034 1 1"]
    for label, cases in (("one-tick", one), ("forward", short)):
        truth, expected, _, _ = reference._execute(baseline, cases, 1)
        payload, actual, record, _ = execute(session, cases, 1)
        for case, got, want in zip(cases, actual, expected):
            reference._match(session, case, got, want)
        if payload != truth:
            raise ValueError("control byte mismatch")
        checks.append(dict(stage=label, **record))
        if label == "forward":
            reverse, actual, record, _ = execute(session, cases[::-1], K, cap=3)
            for case, got, want in zip(cases[::-1], actual, expected[::-1]):
                reference._match(session, case, got, want)
            if reverse != reference.HEADER + b"".join(truth.splitlines(keepends=True)[:0:-1]):
                raise ValueError("reverse control byte mismatch")
            checks.append(dict(stage="reverse", **record))
    archived = mission.historical()
    # Check every archive hash, independently of the current GPU.
    for record in json.loads((HERE / "archive.json").read_bytes())["results"]:
        if hashlib.sha256(record["row"].encode("ascii")).hexdigest() != record["row_sha256"]:
            raise ValueError("invalid historical evidence")
    cases = [" ".join(row.split()[:7]) for row in archived]
    expected = [reference._check(case, row.replace(" ", ",").encode("ascii"), i)
                for i, (case, row) in enumerate(zip(cases, archived))]
    payload, actual, record, _ = execute(session, cases, K)
    for case, got, want in zip(cases, actual, expected):
        reference._match(session, case, got, want)
    if payload != reference.HEADER + ("\n".join(archived)+"\n").replace(" ", ",").encode("ascii"):
        raise ValueError("historical byte mismatch")
    checks.append(dict(stage="archive-18", **record))


def prepare(work, device, max_width, cases):
    if not cases or not 1 <= max_width <= reference.MAX_WIDTH:
        raise ValueError("invalid campaign width or empty plan")
    gpu = reference._select(device)
    arch = "sm_" + gpu["compute_cap"].replace(".", "")
    baseline, target = binaries(work, arch)
    width = min(max_width, len(cases))
    metadata = dict(gpu=gpu, arch=arch, runner="vector4", simulation="cuda-only",
                    cap_mib=CAP_MIB, width=width, max_width=max_width, k=K,
                    flags=list(FLAGS), startup_checks=[],
                    binaries={"baseline": hashlib.sha256(baseline.read_bytes()).hexdigest(),
                              "vector4": hashlib.sha256(target.read_bytes()).hexdigest()})
    session = reference.Session(target, metadata, len(cases), width, K)
    if reference._sample(session, before=True)["memory.free"] <= reference.FREE_MIB:
        raise reference.OutOfMemory("insufficient free VRAM after reserve")
    oracle = reference.Session(baseline, metadata, len(cases), width, 1)
    compare_controls(oracle, session)
    return session, metadata


def run_batch(session, cases, start):
    """Publish only complete, validated batches. Retry allocation failures only."""
    if start < 0 or not 1 <= len(cases) <= session.metadata["width"] or start + len(cases) > session.total:
        raise ValueError("invalid production batch")
    began = time.monotonic()
    session.deadline = began + 7200
    payload = bytearray(reference.HEADER)
    count = logical = physical = 0
    calls = []
    while count < len(cases):
        part = cases[count:count+session.width]
        try:
            result, _, record, sample = execute(session, part, session.k)
        except reference.OutOfMemory:
            if len(part) == 1:
                raise
            calls.append(dict(width=len(part), oom=True))
            session.width = len(part)//2
            continue
        payload.extend(result[len(reference.HEADER):])
        logical += record["world_ticks"]
        physical += record["physical_ticks"]
        calls.append(record)
        count += len(part)
    session.check_time()
    reference.validate(cases, bytes(payload))
    if reference.world_ticks(payload) != logical:
        raise ValueError("batch work accounting mismatch")
    session.metadata["last_batch"] = dict(world_ticks=logical, physical_ticks=physical,
        elapsed_s=time.monotonic()-began, gpu_sample=sample, calls=calls)
    return bytes(payload)


def receipt_physical(payload, calls):
    """Reconstruct exact physical work from each committed child invocation."""
    lines = payload.splitlines(keepends=True)
    if not lines or lines[0] != reference.HEADER:
        raise ValueError("invalid committed CSV")
    pos, physical, logical = 1, 0, 0
    for call in calls:
        if call.get("oom"):
            continue
        width = call["width"]
        part = lines[pos:pos+width]
        if type(width) is not int or width < 1 or len(part) != width:
            raise ValueError("invalid child width")
        if hashlib.sha256(lines[0]+b"".join(part)).hexdigest() != call["output_sha256"]:
            raise ValueError("child output digest mismatch")
        roots = {}
        lt = challenge = 0
        for line in part:
            row = dict(zip(reference.COLUMNS, map(int, line.split(b","))))
            key = row["seed"], row["mode"], row["prefix"]
            root = row["dev_ticks"], row["entry_hash"]
            if roots.setdefault(key, root) != root:
                raise ValueError("inconsistent committed development prefix")
            lt += row["dev_ticks"] + row["live_ticks"]
            challenge += row["live_ticks"]
        pt = sum(v[0] for v in roots.values())+challenge
        if pt != call["physical_ticks"] or lt != call["world_ticks"]:
            raise ValueError("child tick accounting mismatch")
        physical += pt
        logical += lt
        pos += width
    if pos != len(lines):
        raise ValueError("child coverage mismatch")
    return physical, logical


class ProductionCampaign(campaign.Campaign):
    def __init__(self, args):
        self.physical_ticks = 0
        super().__init__(args)

    def advance(self, record):
        folder = self.chunks / f"{record['start']:012d}-{campaign.digest(campaign.encode(record))}"
        physical, logical = receipt_physical((folder / "results.csv").read_bytes(), record["last"]["calls"])
        if physical != record["last"]["physical_ticks"] or logical != record["last"]["world_ticks"]:
            raise ValueError("receipt tick accounting mismatch")
        super().advance(record)
        self.physical_ticks += physical

    def summary(self):
        return dict(super().summary(), runner="vector4", physical_world_ticks=self.physical_ticks,
                    physical_world_ticks_per_second=self.physical_ticks/self.seconds if self.seconds else None,
                    logical_world_ticks=self.ticks,
                    logical_world_ticks_per_second=self.ticks/self.seconds if self.seconds else None)


def rehearse(args):
    """The usual 512-row restart rehearsal, using the new production route."""
    parser = argparse.ArgumentParser(description=rehearse.__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT.with_name("duet-vector4-rehearsal"))
    parser.add_argument("--device", type=int)
    cfg = parser.parse_args(args)
    root = cfg.root.expanduser().resolve()
    if root == build.ROOT or build.ROOT in root.parents:
        parser.error("keep rehearsal outside the repository")
    root.mkdir(exist_ok=True, parents=True)
    cases = [" ".join(row.split()[:7]) for row in mission.historical()] + list(mission.panel(38, True))
    plan, run = root / "dry.txt", root / "run"
    mission.save(plan, cases)
    cmd = [sys.executable, "-BS", __file__, "--root", str(run)]
    if cfg.device is not None:
        cmd.extend(["--device", str(cfg.device)])
    start = time.monotonic()

    def invoke(*args, read=False):
        first = 3600-(time.monotonic()-start)
        if first <= 0:
            raise TimeoutError("rehearsal deadline")
        with subprocess.Popen([*cmd, *args], start_new_session=True,
                              stdout=subprocess.PIPE if read else None) as proc:
            try:
                out, _ = proc.communicate(timeout=first)
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                raise
            if proc.returncode:
                raise RuntimeError("rehearsal child failed")
            return json.loads(out) if read else None

    before = invoke("--verify", read=True)["completed"] if (run/"inputs").exists() else 0
    if not before:
        invoke("--plan", str(plan), "--max-width", "128", "--pause-after-batch")
        first = invoke("--verify", read=True)
        if first["completed"] != 128 or first["batches"] != 1:
            raise ValueError("expected first rehearsal checkpoint")
    invoke("--plan", str(plan))
    result = invoke("--verify", read=True)
    if result["completed"] != 512 or result["batches"] < 2:
        raise ValueError("missing resume or incomplete rehearsal")
    invoke("--plan", str(plan))
    if invoke("--verify", read=True) != result:
        raise ValueError("completed launch changed results")
    mission.audit(run, cases)
    print(json.dumps(dict(dry_run="PASS", historical_matches=18, resumed_from=before,
                          elapsed_seconds=time.monotonic()-start, **result), indent=2))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["rehearse"]:
        return rehearse(argv[1:])
    # Adapt the unchanged controller at its existing module boundary. No
    # mutable process state survives a launcher invocation or changes the legacy CLI.
    adapter = SimpleNamespace(source_id=source_id, read_plan=read_plan, prepare=prepare,
                              run_batch=run_batch, validate=validate, world_ticks=world_ticks)
    old = campaign.backend, campaign.Campaign, campaign.DEFAULT_ROOT, campaign.__doc__
    try:
        campaign.backend, campaign.Campaign, campaign.DEFAULT_ROOT = adapter, ProductionCampaign, DEFAULT_ROOT
        campaign.__doc__ = __doc__
        return campaign.main(argv)
    finally:
        campaign.backend, campaign.Campaign, campaign.DEFAULT_ROOT, campaign.__doc__ = old


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Vector4 campaign stopped. {exc}")
