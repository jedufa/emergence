"""Run an explicit Duet plan on one GPU or resume from verified whole batches.

    python3 -BS campaign.py --plan FILE --detach
    python3 -BS campaign.py --status
    python3 -BS campaign.py --stop
    python3 -BS campaign.py --verify

Use the same --root on each invocation. See OPERATIONS.md before first use.
"""
import argparse
import fcntl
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
import traceback

if __package__:
    from . import backend
else:
    import backend


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
DEFAULT_ROOT = Path.home() / ".local/share/emergence/duet-cuda"
DISK_RESERVE = 2 * 1024**3


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(record):
    return (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sync_dir(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def publish(folder, name, files):
    """Expose the complete directory in one rename. Only the lock holder writes."""
    stage = Path(tempfile.mkdtemp(dir=folder, prefix=".pending-"))
    for filename, data in files.items():
        write(stage / filename, data)
    sync_dir(stage)
    if (folder / name).exists():
        raise FileExistsError(folder / name)
    stage.rename(folder / name)
    sync_dir(folder)


def publish_file(path, data, *, replace=False):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    if replace:
        os.replace(tmp.name, path)
    else:
        os.link(tmp.name, path)
        os.unlink(tmp.name)
    sync_dir(path.parent)


def read_status(root):
    path = root / "status.json"
    return json.loads(path.read_bytes()) if path.exists() else {}


def commit_id():
    if shutil.which("git"):
        run = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True)
        if run.returncode == 0:
            return run.stdout.strip()
    return None


def load_plan(root, path, source, create):
    saved = root / "inputs"
    if not saved.exists():
        if not create or path is None:
            raise ValueError("A new run requires --plan FILE")
        if any(p.name != ".lock" and not p.name.startswith(".pending-") for p in root.iterdir()):
            raise ValueError("Use an empty --root or a directory with its saved inputs")
        data = path.read_bytes()
        manifest = encode(dict(plan_sha256=digest(data), source=source, commit=commit_id(),
                               created=time.time(), plan_path=str(path.resolve())))
        # Validate the exact bytes that we will preserve, even if the caller edits FILE.
        with tempfile.TemporaryDirectory(dir=root, prefix=".pending-") as work:
            snapshot = Path(work) / "plan.txt"
            snapshot.write_bytes(data)
            backend.read_plan(snapshot)
        publish(root, "inputs", {"plan.txt": data, "manifest.json": manifest})
    manifest = (saved / "manifest.json").read_bytes()
    record = json.loads(manifest)
    if record["source"] != source:
        raise ValueError("Source changed. Resume from the original checkout or use a new --root")
    data = (saved / "plan.txt").read_bytes()
    if digest(data) != record["plan_sha256"] or (path is not None and path.read_bytes() != data):
        raise ValueError("Plan mismatch. Preserve the original plan or use another --root")
    return digest(manifest), backend.read_plan(saved / "plan.txt")


class Campaign:
    def __init__(self, args):
        self.args = args
        self.root = args.root
        self.stop_file = self.root / "STOP"
        self.chunks = self.root / "chunks"
        self.notice = None
        self.stop = False
        self.source = backend.source_id()
        self.manifest, self.cases = load_plan(self.root, args.plan, self.source, not args.verify)
        self.total = len(self.cases)
        self.count = self.ticks = self.batches = 0
        self.seconds = 0.0
        self.launch = None
        self.last = {}
        self.audit()

    def audit(self):
        """Recover from the immutable prefix. Never use a status counter as a cursor."""
        launches = {}
        for folder in sorted(self.chunks.iterdir() if self.chunks.exists() else ()):
            if folder.name.startswith(".pending-"):
                continue
            data = (folder / "receipt.json").read_bytes()
            if folder.name != f"{self.count:012d}-{digest(data)}":
                raise ValueError(f"Gap, duplicate or corrupted receipt at {folder}")
            record = json.loads(data)
            launch = record["launch"]
            if launch != self.launch:
                if launch in launches:
                    raise ValueError(f"Out-of-order launch at {folder}")
                raw = (self.root / f"launch-{launch}.json").read_bytes()
                if digest(raw) != launch:
                    raise ValueError(f"Launch provenance mismatch at {folder}")
                info = json.loads(raw)
                if info["manifest"] != self.manifest or info["start"] != self.count:
                    raise ValueError(f"Launch provenance mismatch at {folder}")
                launches[launch] = info["backend"]["width"]
            size = record["count"]
            if (record["start"] != self.count or size != min(launches[launch], self.total - self.count)
                    or size <= 0):
                raise ValueError(f"Wrong batch size or index at {folder}")
            payload = (folder / "results.csv").read_bytes()
            if digest(payload) != record["sha256"]:
                raise ValueError(f"Corrupted results at {folder}")
            backend.validate(self.cases[self.count:self.count + size], payload)
            if backend.world_ticks(payload) != record["last"]["world_ticks"]:
                raise ValueError(f"Incorrect tick count at {folder}")
            self.advance(record)
        prior = read_status(self.root)
        if prior and (prior["manifest"] != self.manifest or prior["completed"] > self.count):
            raise ValueError("Status belongs to another run or committed batches are missing")

    def advance(self, record):
        self.count += record["count"]
        self.batches += 1
        self.last = record["last"]
        self.ticks += self.last["world_ticks"]
        self.seconds += record["seconds"]
        self.launch = record["launch"]

    def detach(self):
        # The fork shares the writer lock. Confirm success only after startup checks.
        reader, writer = os.pipe()
        pid = os.fork()
        log = self.root / "campaign.log"
        if pid:
            os.close(writer)
            print(f"Checking startup. Follow {log} or use --status.", flush=True)
            with os.fdopen(reader) as pipe:
                state = pipe.readline().strip()
            if state not in ("running", "complete"):
                raise RuntimeError(f"Startup {state or 'interrupted'}. See {log}")
            print(f"GPU checks passed. Worker PID {pid}" if state == "running" else "Already complete")
            return False
        os.close(reader)
        self.notice = writer
        os.setsid()
        with open(os.devnull) as nul, log.open("a") as logfile:
            os.dup2(nul.fileno(), 0)
            os.dup2(logfile.fileno(), 1)
            os.dup2(logfile.fileno(), 2)
        return True

    def summary(self):
        return dict(manifest=self.manifest, completed=self.count, total=self.total,
                    batches=self.batches, world_ticks=self.ticks, batch_seconds=self.seconds,
                    world_ticks_per_second=self.ticks / self.seconds if self.seconds else None,
                    remaining_seconds=(self.total - self.count) * self.seconds / self.count
                    if self.count else None, launch=self.launch, last_batch=self.last)

    def report(self, state, **details):
        status = dict(self.summary(), state=state, updated=time.time(), pid=os.getpid(), **details)
        publish_file(self.root / "status.json", encode(status), replace=True)
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {state} {self.count}/{self.total} "
              f"worlds, {self.ticks} ticks", flush=True)
        if self.notice is not None and state != "checking":
            try:
                os.write(self.notice, (state + "\n").encode())
            except BrokenPipeError:
                pass
            finally:
                os.close(self.notice)
                self.notice = None

    def check(self):
        if self.source != backend.source_id():
            raise ValueError("Source changed while running")
        if shutil.disk_usage(self.root).free < DISK_RESERVE:
            raise RuntimeError("Less than 2 GiB free. Free disk space and resume")

    def prepare(self, work):
        self.check()
        self.report("checking")
        limit = min(self.total - self.count, self.args.max_width)
        session, meta = backend.prepare(work, self.args.device, limit, self.cases)
        self.check()
        if not 1 <= meta["width"] <= limit:
            raise ValueError("Backend selected an invalid batch width")
        log = work / "compile.log"
        raw = encode(dict(backend=meta, manifest=self.manifest, start=self.count, time=time.time(),
                          compile_log=log.read_text(errors="replace") if log.exists() else None,
                          device=self.args.device, max_width=self.args.max_width, commit=commit_id()))
        self.launch = digest(raw)
        publish_file(self.root / f"launch-{self.launch}.json", raw)
        return session, meta

    def produce(self, work):
        session, meta = self.prepare(work)
        while self.count < self.total:
            if self.stop or self.stop_file.exists():
                self.report("paused")
                return
            self.check()
            cases = self.cases[self.count:self.count + meta["width"]]
            self.report("running", in_flight=len(cases), width=meta["width"], k=meta["k"])
            start = time.monotonic()
            payload = backend.run_batch(session, cases, self.count)
            backend.validate(cases, payload)
            ticks = backend.world_ticks(payload)
            if ticks != meta["last_batch"]["world_ticks"]:
                raise ValueError("Incorrect tick count from backend")
            self.check()
            record = dict(start=self.count, count=len(cases), sha256=digest(payload), launch=self.launch,
                          last=meta["last_batch"], seconds=time.monotonic() - start, time=time.time())
            raw = encode(record)
            publish(self.chunks, f"{self.count:012d}-{digest(raw)}",
                    {"receipt.json": raw, "results.csv": payload})
            self.advance(record)
            if self.args.pause_after_batch and self.count < self.total:
                self.report("paused")
                return
        self.report("complete")

    def run(self):
        if self.count == self.total:
            self.report("complete")
            return
        if self.stop or self.stop_file.exists():
            self.report("paused")
            return
        self.chunks.mkdir(exist_ok=True)
        work = Path(tempfile.mkdtemp(dir=self.root, prefix="work-"))
        try:
            self.produce(work)
        except Exception as error:
            write(work / "failure.txt", traceback.format_exc().encode())
            self.report("failed", error=str(error), work=work.name)
            raise
        else:
            shutil.rmtree(work)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="persistent run directory")
    cli.add_argument("--plan", type=Path, help="required for a new run")
    cli.add_argument("--device", type=int, help="physical GPU index, default first visible")
    cli.add_argument("--max-width", type=int, default=8192, help="maximum worlds per launch")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="print JSON status")
    mode.add_argument("--stop", action="store_true", help="stop cleanly after the current batch")
    mode.add_argument("--verify", action="store_true", help="audit a stopped run without a GPU")
    mode.add_argument("--pause-after-batch", action="store_true", help="checkpoint once then exit")
    mode.add_argument("--detach", action="store_true", help="run in background after startup checks")
    args = cli.parse_args(argv)
    if (args.device is not None and args.device < 0) or not 1 <= args.max_width <= 8192:
        cli.error("Use --device >= 0 and --max-width between 1 and 8192")
    root = args.root = args.root.expanduser().resolve()
    if root == REPO or REPO in root.parents:
        cli.error("Keep --root outside the repository")
    inspect = args.status or args.stop or args.verify
    if inspect:
        if not (root / ".lock").exists():
            cli.error(f"No campaign in {root}")
    else:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    requested = time.time_ns()
    with (root / ".lock").open("rb" if inspect else "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_NB | (fcntl.LOCK_SH if inspect else fcntl.LOCK_EX))
            active = False
        except BlockingIOError:
            active = True
        stop = root / "STOP"
        if args.status:
            status = read_status(root)
            if not active and status.get("state") in ("checking", "running"):
                status["state"] = "interrupted"
            age = time.time() - status["updated"] if status else None
            status.setdefault("state", "starting" if active else "unstarted")
            print(encode(dict(status, active=active, age_seconds=age,
                              stop_requested=active and stop.exists(), root=str(root))).decode(), end="")
            return
        if args.stop:
            if active:
                stop.touch()
            print("Stop requested." if active else "Already stopped.")
            return
        if active:
            raise RuntimeError("Campaign is locked by another process")
        campaign = Campaign(args)
        if args.verify:
            print(encode(campaign.summary()).decode(), end="")
            return
        # Leave stop requests issued during a long prefix audit intact.
        if stop.exists() and stop.stat().st_mtime_ns < requested:
            stop.unlink()
        if args.detach and not campaign.detach():
            return

        def request_stop(*_):
            campaign.stop = True

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        campaign.run()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Campaign stopped. {exc}")
