"""Replay the prospective assignments using the original late census route."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from ..longitudinal import run as late
from ..unselected import study as early

HERE = Path(__file__).resolve().parent
FAMILIES = ("level", "order")
BUILDS = ("main", "alt")
BRANCHES = ("informative", "opposite", "steady", "sham", "scrambled", "noise", "reset", "ablated")
check, emit, save, p = early.check, early.emit, early.save, early.p


def digest(blob):
    return sha256(blob).hexdigest()


def assignments():
    groups = {}
    seen = set()
    for family in FAMILIES:
        folder = HERE / family
        spec = early.assist.load(folder / "spec.json")
        early.assist.verify(folder, spec)
        seeds, fields, arms = early.assist.design(spec)
        check(spec["name"] == "reversal-" + family and spec["backend"] == "cpu"
              and spec["prefix"] == 57600 and spec["ticks"] == 242 and tuple(arms) == BRANCHES
              and seeds == fields and len(seeds) == 256 and seen.isdisjoint(seeds), "design drift")
        groups[family] = list(seeds)
        seen.update(seeds)
    return groups


def strict(row, seed):
    check(set(row) == set(early.META) | {"capture", "roster", "frame_sha256", "prior_sha256"},
          "census schema")
    check(all(type(row[k]) is int and row[k] >= 0 for k in early.META)
          and row["paid"] <= row["decisions"] and row["end_active"] <= 512
          and (row["ticks"] == 57600 or not row["end_active"]), "census accounting")
    check(all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("frame_sha256", "prior_sha256")),
          "entry hashes")
    check(all(len(rec) == 4 and all(type(x) is int for x in rec) for rec in row["roster"]),
          "roster schema")
    cap = row["capture"]
    if cap is not None:
        check(set(cap) == set(early.CAP) and all(type(v) is str for v in cap.values()), "capture schema")
        check(0 <= int(cap["site"]) < 1024, "capture site")
        strands, n, prefix, readings, base, gain = p.decode(cap)
        check(all(len(s) in p.OFFSETS and all(-3 <= v <= 3 for v in s) for s in strands),
              "strand bounds")
        for key in ("factual_hidden", "altered_hidden"):
            state = list(map(int, cap[key].split()))
            check(len(state) == n and all(abs(v) <= 1023 for v in state + prefix), "hidden bounds")
        check(all(abs(x) <= 1023 for x in readings) and all(abs(x) < 2**30 for x in base),
              "native range")
    late.audit(row, seed)


def transform(cu, level, directory, alternate):
    late.customize(cu, level, directory, alternate)
    source = directory.parent.parent / "autopilot/lifetime/unselected/sample.cpp"
    # Drop only the unused original CLI in the disposable source tree.
    content, marker, _ = source.read_text().partition("int old_sample_main(int argc,char** argv)")
    check(marker, "missing original CLI")
    source.write_text(content)


def stamp(exe, mode, source, extras):
    root = exe.parent / (mode + "-source")
    names = subprocess.check_output(
        ["g++", "-std=c++20", "-DDUET_UNITS=2", "-MM", source.relative_to(early.REPO)],
        cwd=root, text=True).replace("\\\n", " ").split()[1:]
    paths = {(root / name).resolve().relative_to(root) for name in names}
    paths.update((HERE / name).resolve().relative_to(early.REPO) for name in extras)
    return "".join(f"{digest((root / path).read_bytes())}  {path}\n" for path in sorted(paths)).encode()


def develop(exe, seed):
    with tempfile.TemporaryDirectory() as work:
        frame = Path(work) / "frame"
        out = subprocess.check_output([exe, frame], input=f"{seed}\n", text=True)
        meta, cap, roster = out.splitlines()
        row = dict(zip(early.META, map(int, meta.split(",")), strict=True))
        entry = Path(str(frame) + ".entry")
        row.update(capture=dict(zip(early.CAP, cap.split(","), strict=True)) if cap else None,
                   roster=[list(map(int, x.split(":"))) for x in roster.split()],
                   frame_sha256=digest(entry.read_bytes()),
                   prior_sha256=digest(Path(str(entry) + ".prior").read_bytes()))
    strict(row, seed)
    return row


def read(folder, family, groups=None):
    keys = (groups or assignments())[family]
    raw = (folder / (family + ".jsonl")).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    check(len(rows) == len(keys) and b"".join(map(emit, rows)) == raw, "census completeness")
    for row, seed in zip(rows, keys, strict=True):
        strict(row, seed)
    return rows


def run(folder, mode, workers):
    check(1 <= workers <= 16, "workers outside 1..16")
    groups = assignments()
    folder.mkdir(exist_ok=True, parents=True)
    source = late.HERE / "late.cpp"
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(workers) as pool:
        exe = p.stress.driver.old.opening.build(Path(tmp), mode, source, customize=transform)
        extras = ["census.py", "PLAN.md", "../longitudinal/run.py", "../unselected/study.py",
                  "../persistence.py"] + [f + "/" + a for f in FAMILIES
                                         for a in ("manifest.json", "spec.json", "assignments.csv")]
        sources = stamp(exe, mode, source, extras)
        save(folder / (mode + ".sources"), sources)
        cache = folder / ("work-" + mode + "-" + digest(sources))
        cache.mkdir(exist_ok=True)

        def one(seed):
            dest = cache / f"{seed}.json"
            if not dest.exists():
                save(dest, emit(develop(exe, seed)))
            result = json.loads(dest.read_bytes())
            strict(result, seed)
            return result

        for family, keys in groups.items():
            started = time.monotonic()
            tasks = {pool.submit(one, seed): seed for seed in keys}
            results = {}
            try:
                for task in as_completed(tasks):
                    results[tasks[task]] = task.result()
                    if len(results) % 32 == 0:
                        print(mode, family, len(results), "/", len(keys),
                              round(time.monotonic() - started, 1), "s", flush=True)
            except BaseException:
                for task in tasks:
                    task.cancel()
                raise
            payload = b"".join(emit(results[seed]) for seed in keys)
            if mode == "alt":
                check(payload == (folder / (family + ".jsonl")).read_bytes(), "alternate build drift")
            else:
                save(folder / (family + ".jsonl"), payload)
            save(folder / f"{mode}-{family}.sha256", f"{digest(payload)}  {family}.jsonl\n".encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--mode", choices=BUILDS, required=True)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    run(args.folder, args.mode, args.workers)
