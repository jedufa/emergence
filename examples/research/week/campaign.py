"""Start or resume an unattended W32 GPU campaign on Linux. No Python dependencies.

    python3 examples/research/week/campaign.py --detach
    python3 examples/research/week/campaign.py --status
    python3 examples/research/week/campaign.py --stop

A completed batch is the restart unit. The launcher never appends partial results,
replaces an existing batch, or falls back to CPU for production. No clock changes.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import analyze, plan
else:
    import analyze
    import plan

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NATIVE = REPO / "engine/perf/cuda_full_evolution_v2/native"
DEFAULT_ROOT = Path.home() / ".local/share/emergence/w32-week"
HEADER = (",".join(plan.PANEL_HEADER) + "\n").encode("ascii")
LIMIT = 8192
MIB = 1024**2
FREE_DISK = 2048 * MIB
FREE_VRAM_MIB = 768
HOT, COOL = 83, 75


class OutOfMemory(RuntimeError):
    """Only explicit CUDA allocation errors permit a smaller retry."""


class Pause(Exception):
    """An intentional, recoverable stop before committing a partial batch."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    files = [HERE / name for name in (
        "campaign.py", "plan.py", "analyze.py", "protocol.hpp", "overlay.hpp",
        "reference.cpp", "runner.cu",
    )] + [NATIVE / "full_evolution_v2.cu", NATIVE / "serial_host_v1.hpp",
         HERE.parent / "w32_study.hpp"]
    return {str(p.relative_to(REPO)): digest(p.read_bytes()) for p in files}


def atomic(path, value):
    data = value if isinstance(value, bytes) else (json.dumps(
        value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def recover(root):
    """Uncommitted .part files are ignored. Missing or changed evidence is fatal."""
    start = sum(len(rows) for _, rows in analyze.chunks(root))
    if start < read_json(root / "status.json").get("cases", 0):
        raise ValueError("published results are missing from the end of this run")
    return start


def device(identifier):
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi is missing. Run on the NVIDIA host with the driver utilities "
                           "on PATH. Use --smoke-cpu for a CPU-only check.")
    cols = ("uuid", "name", "driver_version", "compute_cap", "memory.total",
            "memory.free", "temperature.gpu", "utilization.gpu")
    r = subprocess.run(["nvidia-smi", "-i", identifier, "--query-gpu=" + ",".join(cols),
                        "--format=csv,noheader,nounits"], capture_output=True, text=True,
                       check=True, timeout=10)
    rows = list(csv.reader(r.stdout.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != len(cols):
        raise RuntimeError("expected exactly one GPU from nvidia-smi")
    info = dict(zip(cols, rows[0]))
    for key in ("memory.total", "memory.free", "temperature.gpu"):
        info[key] = int(info[key])
    if not info["uuid"].startswith("GPU-") or not re.fullmatch(r"\d+\.\d", info["compute_cap"]):
        raise RuntimeError("cannot identify CUDA device or compute capability")
    return info


def build(directory, arch=None, check_stop=None):
    """Compile the real host reference and optionally the standalone GPU path."""
    if not shutil.which("g++"):
        raise RuntimeError("g++ is missing. A Linux C++20 host compiler on PATH is required.")
    host = ["g++", "-std=c++20", "-O3", "-fno-strict-aliasing"]
    reference = directory / "reference"
    commands = [[*host, "-DWEEK_CPU_MAIN", "reference.cpp", "-o", str(reference)]]
    if arch:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            for base in (os.getenv("CUDA_HOME"), os.getenv("CUDA_PATH"), "/usr/local/cuda"):
                if base and (Path(base) / "bin/nvcc").is_file():
                    nvcc = str(Path(base) / "bin/nvcc")
                    break
        if not nvcc:
            raise RuntimeError("nvcc is missing. Put CUDA's bin on PATH or set CUDA_HOME.")
        nvcc = Path(nvcc).resolve()
        lib = nvcc.parents[1] / "lib"
        extra = ["-L" + str(lib)] if (lib / "libcudart_static.a").is_file() else []
        obj = str(directory / "reference.o")
        commands += [[*host, "-c", "reference.cpp", "-o", obj],
                     [str(nvcc), "-std=c++17", "-O3", f"-arch=sm_{arch}", "--extended-lambda",
                      "--expt-relaxed-constexpr", "-Xcompiler=-fno-strict-aliasing",
                      "runner.cu", obj, *extra, "-o", str(directory / "runner")]]
    versions = {}
    for command in commands:
        driver = command[0]
        if driver not in versions:
            versions[driver] = subprocess.check_output(
                [driver, "--version"], text=True, timeout=15).strip()
        if check_stop:
            check_stop()
        with subprocess.Popen(command, cwd=HERE, start_new_session=True) as proc:
            try:
                limit = time.monotonic() + 600
                while proc.poll() is None:
                    if check_stop:
                        check_stop()
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        if time.monotonic() > limit:
                            raise TimeoutError("compilation timed out")
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, command)
    return {"commands": commands, "compilers": versions, "binaries": {
        name: digest((directory / name).read_bytes())
        for name in (["reference", "runner"] if arch else ["reference"])
    }}


def execute(binary, cases, k, watch=None, *, follow=True):
    payload = "".join(",".join(map(str, row)) + "\n" for row in cases).encode("ascii")
    started = time.monotonic()
    command = [binary, "--k", str(k)]
    if follow:
        command.append("--follow")
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as process:
        try:
            while True:
                try:
                    output, err = process.communicate(payload, timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    payload = None
                    if watch:
                        watch()
                    if time.monotonic() - started > 3600:
                        raise TimeoutError(f"{binary.name} did not complete in an hour")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if process.returncode:
        error = OutOfMemory if process.returncode == 75 else RuntimeError
        raise error(f"{binary.name} exited {process.returncode} " + err.decode(errors="replace")[-2000:])
    if len(output) > 16384 * len(cases):
        raise ValueError("unexpectedly large result")
    rows = list(csv.reader(output.decode("ascii").splitlines()))
    n = len(cases)
    if len(rows) != n * (2 if follow else 1) or any(len(row) != len(plan.HEADER) for row in rows):
        raise ValueError(f"{binary.name} returned incomplete data")
    if follow:
        joined = [a + b for a, b in zip(rows[:n], rows[n:])]
        plan.validate_panel(cases, joined)
        return joined
    plan.validate(cases, rows)
    return rows


def match(actual, expected):
    if actual != expected:
        for i, (row, ref) in enumerate(zip(actual, expected)):
            if row != ref:
                names = [name for name, a, b in zip(plan.PANEL_HEADER, row, ref) if a != b]
                raise ValueError(f"CPU/GPU mismatch in lane {i} on {names}")
        raise ValueError("CPU/GPU output lengths differ")


def capacity(gpu, maximum):
    # State + overlay are bounded by 512 KiB per lane. Reserve driver/display space.
    lanes = min(maximum, (gpu["memory.free"] - FREE_VRAM_MIB) * 2)
    return max(0, lanes // plan.BUNDLE * plan.BUNDLE)


def require_activity(rows):
    """Parity on empty or inert worlds is not a useful positive control."""
    for name in ("alive", "births", "breeders", "attempts", "spoiled", "reads", "mutations"):
        column = plan.HEADER.index(name)
        if not any(int(row[column]) > 0 for row in rows):
            raise ValueError(f"calibration did not exercise {name}")


def spot_lanes(start, rows):
    """Rotate through arms. Include one opportunity to check actual selection if possible."""
    epoch = start // 65536
    first = (epoch * 67 + 5) % len(rows)
    arm = (epoch * 5 + 8) % plan.BUNDLE
    live = [i for i in range(arm, len(rows), plan.BUNDLE) if rows[i][7] != "0"]
    # Prefer worlds that actually reached the held-out part of the trajectory.
    trained = [i for i in live if len(rows[i]) > 8 and rows[i][8] != "0"]
    candidates = trained or live
    second = candidates[epoch % len(candidates)] if candidates else arm
    if first == second:
        first = (first + 1) % len(rows)
    return first, second


def tune(directory, maximum, before, watch):
    """Check every output, even during timing. Include process and input costs."""
    cpu, cuda = directory / "reference", directory / "runner"
    small = plan.calibration(2 * plan.BUNDLE)
    expected = execute(cpu, small, 1)
    require_activity(expected)
    records = []
    # Check longer runs with an odd number of ticks across chunk boundaries.
    long = [(*small[i][:5], 401, 626) for i in (0, 6, 8, 15)]
    long_rows = execute(cpu, long, 1)
    for offset in range(0, len(small), maximum):
        before()
        chunk = slice(offset, offset + maximum)
        match(execute(cuda, small[chunk], 1, watch), expected[chunk])
    for k in (1, 32):
        before()
        match(execute(cuda, long, k, watch), long_rows)

    def bench(width, k, offset, inputs, oracle):
        order = [(offset - i) % len(inputs) for i in range(width)]
        cases = [inputs[i] for i in order]
        before()
        start = time.monotonic()
        observed = execute(cuda, cases, k, watch)
        elapsed = time.monotonic() - start
        match(observed, [oracle[i] for i in order])
        records.append({"width": width, "k": k, "seconds": elapsed, "ticks": sum(inputs[0][-2:]) + plan.extension(inputs[0][-1]),
                        "cases_per_second": width / max(elapsed, 1e-6)})

    for width in sorted({min(maximum, n) for n in (128, 512, 1024, 2048, 4096, LIMIT)}):
        try:
            for k in (8, 32):
                bench(width, k, k + 1, small, expected)
        except OutOfMemory:
            break
    if not records:
        raise OutOfMemory("no calibration batch fits")
    # Recheck the leaders on longer trajectories to dilute fixed launch costs.
    candidates = sorted(records, key=lambda x: -x["cases_per_second"])[:2]
    choices = []
    for row in candidates:
        try:
            bench(row["width"], row["k"], 13, long, long_rows)
            choices.append((records[-1]["cases_per_second"],
                            row["width"], row["k"]))
        except OutOfMemory:
            continue
    if not choices:
        raise OutOfMemory("GPU memory unavailable on second timing pass")
    _, width, k = max(choices)
    return width, k, records


class Campaign:
    def __init__(self, args):
        self.args = args
        self.root = args.root
        self.limit = args.max_cases
        self.duration = args.hours * 3600
        self.fingerprint = sources()
        self.status_path = self.root / "status.json"
        self.stop_file = self.root / "STOP"
        self.requested = False
        self.notice = None
        self.launch_device = None
        self.started = None
        self.last_log = 0
        manifest_path = self.root / "manifest.json"
        if manifest_path.exists():
            if read_json(manifest_path).get("source") != self.fingerprint:
                raise ValueError("run source differs. Use its original checkout or specify a new --root.")
        else:
            if any(p.name != ".lock" for p in self.root.iterdir()):
                raise ValueError("choose a new empty --root or a directory with its manifest")
            commit = "unavailable"
            if shutil.which("git"):
                git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                     capture_output=True, text=True)
                if git.returncode == 0:
                    commit = git.stdout.strip()
            atomic(manifest_path, {"source": self.fingerprint, "commit": commit,
                                   "schema": list(plan.PANEL_HEADER), "bundle": plan.BUNDLE,
                                   "total": plan.TOTAL, "created": time.time()})
        (self.root / "chunks").mkdir(exist_ok=True)
        self.stop_file.unlink(missing_ok=True)
        self.cases = recover(self.root)
        prior = read_json(self.status_path)
        self.previous = prior.get("seconds", None if self.cases else 0)
        if (type(self.previous) not in (int, float) or not math.isfinite(self.previous)
                or self.previous < 0):
            raise ValueError("missing or invalid cumulative production time in status.json")
        # A summary-only repeat has no new build or device sample. Keep its actual
        # provenance, and retain the high-water marks over all launches.
        self.receipt = prior.get("receipt")
        self.gpu = prior.get("gpu", {})
        self.width = prior.get("width", 0)
        self.k = prior.get("k", 0)
        self.peak_temp = prior.get("sampled_peak_temperature_c", 0)
        self.peak_util = prior.get("sampled_peak_gpu_percent", 0)
        self.peak_used_mib = prior.get("sampled_peak_device_used_mib", 0)
        self.last_spot = prior.get("last_cpu_spot_indices", [])

    def detach(self):
        # Parent stays connected through compilation and the parity/timing gate.
        # The open file description, hence the exclusive lock, survives fork.
        sys.stdout.flush()
        reader, writer = os.pipe()
        pid = os.fork()
        log = self.root / "campaign.log"
        if pid:
            os.close(writer)
            print(f"Checking GPU. Follow {log} or use --status.", flush=True)
            with os.fdopen(reader) as pipe:
                result = pipe.readline().strip()
            if result not in ("ready", "complete"):
                raise RuntimeError(f"GPU startup {result or 'interrupted'}. See {log}")
            print(f"GPU checks passed. Running as PID {pid}." if result == "ready"
                  else "Requested work is already complete.")
            return False
        os.close(reader)
        self.notice = writer
        os.setsid()
        with open(os.devnull) as nul, log.open("a") as logfile:
            os.dup2(nul.fileno(), 0)
            os.dup2(logfile.fileno(), 1)
            os.dup2(logfile.fileno(), 2)
        return True

    def seconds(self):
        return self.previous + (time.monotonic() - self.started if self.started is not None else 0)

    def report(self, state, message="", *, force=False):
        elapsed = self.seconds()
        rate = self.cases / elapsed if elapsed else 0
        estimate = max(self.cases, int(min(self.limit, rate * self.duration)))
        status = dict(state=state, pid=os.getpid(), cases=self.cases, next_index=self.cases,
                      seconds=elapsed, width=self.width, k=self.k, gpu=self.gpu, message=message,
                      case_rate=rate, eta_cases=estimate, max_cases=self.limit, hours=self.args.hours,
                      updated=time.time(), receipt=self.receipt, last_cpu_spot_indices=self.last_spot,
                      sampled_peak_temperature_c=self.peak_temp,
                      sampled_peak_gpu_percent=self.peak_util,
                      sampled_peak_device_used_mib=self.peak_used_mib)
        atomic(self.status_path, status)
        if force or time.monotonic() - self.last_log >= 60:
            print(f"{state} {self.cases:,} complete, {elapsed / 3600:.3f} h, "
                  f"{rate:.2f} cases/s, projected {estimate:,}. {message}", flush=True)
            self.last_log = time.monotonic()
        if self.notice is not None and state in ("ready", "paused", "failed", "complete"):
            try:
                os.write(self.notice, (state + "\n").encode())
            except BrokenPipeError:
                pass  # The interactive terminal already closed.
            finally:
                os.close(self.notice)
                self.notice = None

    def check_stop(self):
        if self.requested or self.stop_file.exists():
            raise Pause("Stop requested. Restart with the same command to continue.")

    def sample(self):
        self.gpu = device(self.launch_device)
        if self.gpu["uuid"] != self.launch_device:
            raise RuntimeError("CUDA device identity changed")
        self.peak_temp = max(self.peak_temp, self.gpu["temperature.gpu"])
        self.peak_used_mib = max(self.peak_used_mib, self.gpu["memory.total"] - self.gpu["memory.free"])
        util = self.gpu["utilization.gpu"]
        if util.isdecimal():
            self.peak_util = max(self.peak_util, int(util))

    def watch(self):
        """Heartbeat during long GPU calls. Only safety failures interrupt a batch."""
        if self.started is None:
            self.check_stop()
        self.sample()
        if self.gpu["temperature.gpu"] >= 88:
            raise Pause("GPU reached 88 C. Incomplete batch discarded. Check cooling before resuming.")
        self.report("running" if self.started is not None else "checking", "Batch in flight")

    def before(self):
        self.check_stop()
        if shutil.disk_usage(self.root).free < FREE_DISK + LIMIT * 16384:
            raise Pause("Less than the 2 GiB reserve plus batch space. Free space and resume.")
        self.sample()
        if self.gpu["temperature.gpu"] >= HOT:
            while self.gpu["temperature.gpu"] > COOL:
                self.report("cooling", f"Waiting until GPU temperature is at most {COOL} C")
                if self.started is not None and self.seconds() >= self.duration:
                    return
                for _ in range(20):
                    time.sleep(1)
                    self.check_stop()
                self.sample()

    def prepare(self, directory):
        self.check_stop()
        identifier = self.args.device
        if identifier is None:
            identifier = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        if not identifier or identifier == "-1":
            raise ValueError("no visible GPU. Select a physical device with --device.")
        self.gpu = device(identifier)
        self.launch_device = self.gpu["uuid"]
        os.environ["CUDA_VISIBLE_DEVICES"] = self.launch_device
        self.report("building", f"Compiling for {self.gpu['name']}", force=True)
        identity = build(directory, self.gpu["compute_cap"].replace(".", ""), self.check_stop)
        if self.fingerprint != sources():
            raise RuntimeError("source changed during compilation")
        self.before()
        max_width = min(capacity(self.gpu, self.args.max_width), self.limit - self.cases)
        if not max_width:
            raise Pause("Insufficient free GPU memory. Free VRAM and resume.")
        settings = {"hours": self.args.hours, "max_width": self.args.max_width,
                    "max_cases": self.limit, "free_vram_mib": FREE_VRAM_MIB,
                    "cooldown_c": HOT, "resume_c": COOL, "abort_c": 88}
        record = {"gpu": self.gpu, "settings": settings, "start": self.cases,
                  "time": time.time(), **identity}
        receipt = self.root / f"launch-{time.time_ns()}.json"
        atomic(receipt, record)
        self.receipt = receipt.name
        self.report("checking", "Checking CPU parity and measuring GPU widths", force=True)
        self.width, self.k, results = tune(directory, max_width, self.before, self.watch)
        record.update(tuning=results, width=self.width, k=self.k)
        atomic(receipt, record)
        self.check_stop()
        self.report("ready", f"Selected batch {self.width}, K={self.k}", force=True)

    def produce(self, directory):
        self.started = time.monotonic()
        next_check = self.cases
        while self.cases < self.limit and self.seconds() < self.duration:
            self.before()
            if self.seconds() >= self.duration:
                break
            count = min(capacity(self.gpu, self.width), self.limit - self.cases)
            if count < plan.BUNDLE:
                raise Pause("No memory for a complete treatment block. Free VRAM and resume.")
            cases = plan.batch(self.cases, count)
            if len(cases) != count:
                raise ValueError("design supplied the wrong batch size")
            try:
                rows = execute(directory / "runner", cases, self.k, self.watch)
            except OutOfMemory:
                smaller = (count // 2 // plan.BUNDLE) * plan.BUNDLE
                if not smaller:
                    raise
                self.width = smaller
                self.report("retry", f"Allocation failed. Retrying at {self.width} lanes", force=True)
                continue
            lanes = ()
            if self.cases >= next_check:
                if self.fingerprint != sources():
                    raise RuntimeError("source changed during run")
                # Recheck real long-horizon worlds, independently of short calibration.
                lanes = spot_lanes(self.cases, rows)
                match([rows[i] for i in lanes], execute(directory / "reference",
                                                       [cases[i] for i in lanes], 1))
                next_check = (self.cases // 65536 + 1) * 65536
            data = HEADER + "".join(",".join(row) + "\n" for row in rows).encode("ascii")
            name = f"{self.cases:012d}-{count:06d}-{digest(data)}.csv"
            # Persist active time first so a crash after the rename cannot
            # credit a whole batch of work while resetting its time budget.
            self.report("committing", f"Saving {count} validated worlds")
            atomic(self.root / "chunks" / name, data)
            if lanes:
                self.last_spot = [self.cases + i for i in lanes]
            self.cases += count
            self.report("running", f"Last batch {count} worlds, K={self.k}",
                        force=self.cases == count)

    def run(self):
        state, message = "complete", "Reached case limit or active time budget."
        try:
            if self.cases < self.limit and self.previous < self.duration:
                with tempfile.TemporaryDirectory(prefix="compile-", dir=self.root) as tmp:
                    self.prepare(Path(tmp))
                    self.produce(Path(tmp))
        except Pause as stop:
            state, message = "paused", str(stop)
        self.previous = self.seconds()
        self.started = None
        if self.fingerprint != sources():
            raise RuntimeError("source changed, skipping analysis")
        if self.cases and shutil.disk_usage(self.root).free > FREE_DISK:
            self.report("analyzing", "Summarizing complete treatment blocks", force=True)
            subprocess.run([sys.executable, HERE / "analyze.py", self.root], check=True)
        self.report(state, message, force=True)


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="directory outside the source tree")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--status", action="store_true", help="show current status without starting")
    modes.add_argument("--stop", action="store_true", help="request a clean stop after the current batch")
    modes.add_argument("--detach", action="store_true", help="continue in the background, logging to campaign.log")
    modes.add_argument("--smoke-cpu", action="store_true", help="check the CPU reference only, no campaign")
    modes.add_argument("--build-only", metavar="ARCH", help="compile and link without running GPU, e.g. 75")
    parser.add_argument("--device", help="physical GPU index or UUID, defaults to first visible GPU")
    parser.add_argument("--hours", type=float, default=168, help="cumulative production hours, default 168")
    parser.add_argument("--max-width", type=int, default=LIMIT, help="upper limit on worlds in one CUDA batch")
    parser.add_argument("--max-cases", type=int, default=plan.TOTAL, help="cumulative cap, not an increment")
    args = parser.parse_args(argv)
    args.root = args.root.expanduser().resolve()
    if args.build_only is not None and not re.fullmatch(r"[1-9]\d{1,2}", args.build_only):
        parser.error("--build-only requires an architecture number such as 75")
    if not math.isfinite(args.hours * 3600) or args.hours <= 0:
        parser.error("--hours must be finite and positive")
    if not plan.BUNDLE <= args.max_width <= LIMIT:
        parser.error(f"--max-width must be between {plan.BUNDLE} and {LIMIT}")
    if not 0 < args.max_cases <= plan.TOTAL or args.max_cases % plan.BUNDLE:
        parser.error(f"--max-cases must be a positive multiple of {plan.BUNDLE} up to {plan.TOTAL}")
    if args.root == REPO or REPO in args.root.parents:
        parser.error("keep the campaign directory outside the source tree")
    return args


def main(argv=None):
    args = arguments(argv)
    if args.smoke_cpu or args.build_only:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            build(directory, args.build_only)
            cases = plan.calibration(2 * plan.BUNDLE)
            rows = execute(directory / "reference", cases, 1)
            require_activity(rows)
            match(rows[::-1], execute(directory / "reference", cases[::-1], 1))
            print(f"CPU smoke passed for {len(rows)} lanes at both horizons, GPU execution not tested.")
        return
    root = args.root
    if (args.status or args.stop) and not (root / ".lock").exists():
        raise ValueError(f"No campaign in {root}")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            active = False
        except BlockingIOError:
            active = True
        if args.status:
            print(json.dumps({"active": active, **read_json(root / "status.json")}, indent=2))
            return
        if args.stop:
            if active:
                (root / "STOP").touch()
            print("Stop requested." if active else "Already stopped.")
            return
        if active:
            raise RuntimeError(f"Campaign already running in {root}")
        run = Campaign(args)
        if args.detach and not run.detach():
            return

        def stop(*_):
            run.requested = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        try:
            run.run()
        except Exception as exc:
            run.report("failed", str(exc), force=True)
            raise


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Campaign stopped. {error}")
