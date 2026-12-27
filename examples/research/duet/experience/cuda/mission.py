"""Run only the engineering rehearsal, or write a separate frozen science plan."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if __package__:
    from . import backend
else:
    import backend

HERE = Path(__file__).resolve().parent
DEFAULT = Path.home() / ".local/share/emergence/duet-rehearsal"
SIZES = (4096, 8192, 16384, 32768, 65536)


def panel(n, dry=False):
    for i in range(n):
        seed = (2738000000 if dry else 2538000000) + (717217*i+18941) % 1000000
        field = (2738500000+i if dry else 2638000000+(301123*i+63219) % 1000000)
        for mode in range(3):
            for law, action in [(0, 0), (2, 0), (0, 4)] + ([(0, 1), (0, 2)] if mode else []):
                yield f"{seed} {mode} {law} {action} {field} 57600 14400"


def historical():
    records = json.loads((HERE / "archive.json").read_bytes())["results"]
    if len(records) != 18 or not all(r["passed"] for r in records):
        raise ValueError("incomplete historical controls")
    return [r["row"] for r in records]


def save(path, lines):
    data = ("\n".join(lines)+"\n").encode("ascii")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Different file exists at {path}")
    else:
        with path.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    print(path, sha256(data).hexdigest(), flush=True)


def audit(root, cases):
    # Compare emitted identifiers and fingerprints. No simulated steps here.
    archived = historical()
    prefixes = {}
    count = 0
    for folder in sorted((root / "chunks").iterdir()):
        if folder.name.startswith(".pending-"):
            continue
        with (folder / "results.csv").open(newline="") as stream:
            for r in csv.DictReader(stream):
                if " ".join(r[k] for k in backend.INPUT) != cases[count]:
                    raise ValueError(f"unexpected case {count}")
                if count < len(archived) and " ".join(r.values()) != archived[count]:
                    raise ValueError(f"historical mismatch {count}")
                key = r["seed"], r["mode"]
                if prefixes.setdefault(key, r["entry_hash"]) != r["entry_hash"]:
                    raise ValueError(f"inconsistent prefix {key}")
                count += 1
    if count != len(cases):
        raise ValueError("incomplete result")


def dry(root, device, width):
    start = time.monotonic()
    root = root.expanduser().resolve()
    root.mkdir(exist_ok=True, parents=True)
    plan = root / "dry.txt"
    run = root / "run"
    cases = [" ".join(row.split()[:7]) for row in historical()] + list(panel(38, True))
    save(plan, cases)
    cmd = [sys.executable, "-BS", HERE / "campaign.py", "--root", run]
    if device is not None:
        cmd.extend(["--device", str(device)])

    def invoke(*args, read=False):
        left = 3600 - (time.monotonic()-start)
        if left <= 0:
            raise TimeoutError("dry run reached one hour")
        with subprocess.Popen([*cmd, *args], start_new_session=True,
                              stdout=subprocess.PIPE if read else None) as proc:
            try:
                out, _ = proc.communicate(timeout=left)
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                raise
            if proc.returncode:
                raise RuntimeError(f"dry run failed at {args}")
            if read:
                return json.loads(out)

    # A previous interruption may already have published part of the prefix.
    before = invoke("--verify", read=True)["completed"] if (run/"inputs").exists() else 0
    if not before:
        invoke("--plan", plan, "--max-width", str(min(128, width)), "--pause-after-batch")
        first = invoke("--verify", read=True)
        if not 0 < first["completed"] < len(cases) or first["batches"] != 1:
            raise RuntimeError("expected a single committed prefix")
    invoke("--plan", plan, "--max-width", str(width))
    result = invoke("--verify", read=True)
    if result["completed"] != len(cases) or result["batches"] < 2:
        raise RuntimeError("missing resume or incomplete dry run")
    invoke("--plan", plan)
    if invoke("--verify", read=True) != result:
        raise RuntimeError("completed launch changed results")
    audit(run, cases)
    print(json.dumps(dict(dry_run="PASS", elapsed_seconds=time.monotonic()-start,
                          resumed_from=before, historical_matches=18, **result), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    d = subs.add_parser("dry")
    d.add_argument("--root", type=Path, default=DEFAULT)
    d.add_argument("--device", type=int)
    d.add_argument("--max-width", type=int, default=8192)
    s = subs.add_parser("plan", help="generate only, never launch")
    s.add_argument("--origins", type=int, choices=SIZES, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "dry":
        if not 1 <= args.max_width <= 8192:
            parser.error("invalid width")
        dry(args.root, args.device, args.max_width)
    else:
        save(args.out, panel(args.origins))


if __name__ == "__main__":
    main()
