"""Measure Duet speed and explicit VRAM on identical dry-run cases, using one idle GPU."""
import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SPRINT = HERE.parent / "sprint"
sys.path.insert(0, str(HERE.parent))
import backend
import build
import mission

BASE = "cbb9169a610988e2e3ff441fc9e91b7e8f8e092ec0eeb1cf0a655ed762860ad0"
STREAM = {"stream": [], "cache": ["-DSTREAM_CACHE"], "alleles": ["-DSTREAM_ALLELES"],
          "both": ["-DSTREAM_CACHE", "-DSTREAM_ALLELES"],
          "weather": ["-DSTREAM_WEATHER"],
          "all": ["-DSTREAM_CACHE", "-DSTREAM_ALLELES", "-DSTREAM_WEATHER"]}
MIB = 1 << 20


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


def sources():
    return dict(base=build.source_id(), mission_sha256=sha256((HERE.parent / "mission.py").read_bytes()).hexdigest(), files={
        f.relative_to(HERE.parent).as_posix(): sha256(f.read_bytes()).hexdigest()
        for folder in (SPRINT, HERE) for f in sorted(folder.rglob("*"))
        if f.is_file() and f.suffix in (".cu", ".cuh", ".h", ".hpp", ".cpp", ".py")
    })


def compile_all(root, target, blocks, names):
    snapshot = sources()
    if snapshot["base"] != BASE:
        raise ValueError("the frozen runner has changed, review before comparing")
    save(root / "sources.json", snapshot)
    baseline, _ = build.build(root / "baseline", target)
    engines = {"baseline": baseline}
    nvcc = build.compiler()
    lib = nvcc.parents[1] / "lib"
    extra = ["-L" + str(lib)] if (lib / "libcudart_static.a").exists() else []
    for name in names[1:]:
        folder = root / name
        folder.mkdir()
        engines[name] = folder / "duet-gpu"
        source = (SPRINT if name == "sprint" else HERE) / "runner.cu"
        command = [nvcc, "-ccbin", os.getenv("CXX", "g++"), "-std=c++17", "-O3",
                   "-arch=" + target, "--extended-lambda", "--expt-relaxed-constexpr",
                   "-Xcompiler=-fno-strict-aliasing", "-Xptxas=-v",
                   f"-DSPRINT_MIN_BLOCKS={blocks}", *STREAM.get(name, []), source,
                   baseline.parent / "host.o", *extra, "-o", engines[name]]
        with (folder / "compile.log").open("w") as log:
            print(*command, file=log, flush=True)
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    if sources() != snapshot:
        raise RuntimeError("source changed during build")
    save(root / "build.json", dict(arch=target, blocks=blocks, binary_sha256={
        name: sha256(path.read_bytes()).hexdigest() for name, path in engines.items()
    }))
    return engines


def idle(uuid):
    busy = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
        "--format=csv,noheader,nounits"], text=True, timeout=15).strip()
    if busy:
        raise RuntimeError("another compute process is active on the selected GPU")


@contextmanager
def telemetry(folder, uuid, timed):
    # Identical sampler for all timed executables. These are whole-device
    # snapshots, with driver and display included. Short peaks can be missed.
    if not timed:
        yield
        return
    with (folder / "device.csv").open("w") as out:
        command = ["nvidia-smi", "-i", uuid,
                   "--query-gpu=memory.used,temperature.gpu,utilization.gpu",
                   "--format=csv,noheader,nounits", "--loop-ms=500"]
        with subprocess.Popen(command, stdout=out) as sampler:
            try:
                yield
            finally:
                sampler.terminate()
                try:
                    sampler.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    sampler.kill()


def device_peaks(folder):
    samples = []
    with (folder / "device.csv").open() as stream:
        for row in csv.reader(stream):
            if len(row) == 3 and all(x.strip().isdigit() for x in row[:2]):
                samples.append((int(row[0]), int(row[1])))
    return dict(device_samples=len(samples),
                sampled_device_mib=max((x[0] for x in samples), default=None),
                sampled_temperature_c=max((x[1] for x in samples), default=None))


def accounting(name, rows, folder, budget, k):
    # The per-slot tally and entry hash must agree before deduplicating
    # any development. Every live challenge contributes its executed ticks.
    prefixes = {}
    for r in rows:
        key = r["seed"], r["mode"], r["prefix"]
        entry = r["dev_ticks"], r["entry_hash"]
        if prefixes.setdefault(key, entry) != entry:
            raise ValueError(f"{folder} inconsistent entry for {key}")
    logical = sum(r["dev_ticks"] + r["live_ticks"] for r in rows)
    shared = sum(x[0] for x in prefixes.values()) + sum(r["live_ticks"] for r in rows)
    executed = logical if name == "baseline" else shared
    # ABI at the launch revision: 265472 native + 236592 overlay bytes.
    n = len(rows)
    if name == "baseline":
        peak = n * (502064 + 4)
    elif name == "sprint":
        peak = n * 502064 + 32 * max(1, n - len(prefixes))
    else:
        stats = json.loads((folder / "stream.json").read_bytes())
        required = ("executed_ticks", "peak_explicit_bytes", "available_bytes",
                    "reserve_bytes", "pools", "launches")
        if any(type(stats.get(key)) is not int or stats[key] < 0 for key in required):
            raise ValueError(f"{folder} malformed stream counters")
        peak = stats["peak_explicit_bytes"]
        if not (0 < peak <= budget * MIB and stats["pools"] and stats["launches"]
                and peak + stats["reserve_bytes"] <= stats["available_bytes"]):
            raise ValueError(f"{folder} VRAM budget or dispatch accounting error")
        seeds = len({r["seed"] for r in rows})
        slots = stats["pool_slots"]
        has_packets = "-DSTREAM_WEATHER" in STREAM[name]
        extra = (slots*8 + min(slots, seeds)*2048*k) if has_packets else 0
        if peak != slots*502300 + extra or stats["weather_bytes"] != extra:
            raise ValueError(f"{folder} incorrect pool byte count")
        if ((stats["generated_seed_ticks"] > 0) != has_packets
                or stats["generated_seed_ticks"] > stats["transition_blocks"]*k
                or stats["terminal_readbacks"] + stats["extinct_siblings"] != n
                or stats["development_roots"] != len(prefixes)):
            raise ValueError(f"{folder} unexpected dispatch accounting")
        if stats["executed_ticks"] != executed:
            raise ValueError(f"{folder} expected {executed} steps, got {stats['executed_ticks']}")
    return logical, executed, peak


def run(root, engines, gpu, name, label, cases, k, budget, expected=None):
    folder = root / f"{label}-{name}"
    folder.mkdir()
    (folder / "cases.txt").write_text("\n".join(cases) + "\n")
    exe = folder / "runner"
    exe.symlink_to(engines[name])
    session = backend.Session(exe, dict(gpu=gpu, width=len(cases)), len(cases), len(cases), k)
    uuid = session.uuid
    idle(uuid)
    timed = label.startswith("round-")
    # The frozen backend copies the environment into its subprocess.
    # Run sequentially, with one new path per call. No automatic OOM
    # retries or splits: they would invalidate the work and time accounting.
    if name in STREAM:
        os.environ["DUET_STREAM_BUDGET_MIB"] = str(budget)
        os.environ["DUET_STREAM_STATS"] = str(folder / "stream.json")
    else:
        os.environ.pop("DUET_STREAM_BUDGET_MIB", None)
        os.environ.pop("DUET_STREAM_STATS", None)
    with telemetry(folder, uuid, timed):
        start = time.monotonic()
        payload, rows, process_seconds, sample = backend._execute(session, cases, k)
        elapsed = time.monotonic() - start
    (folder / "results.csv").write_bytes(payload)
    save(folder / "batch.json", dict(elapsed_s=elapsed, process_s=process_seconds, gpu_sample=sample))
    if expected is not None and payload != expected:
        for i, (got, want) in enumerate(zip(payload.splitlines()[1:], expected.splitlines()[1:])):
            if got != want:
                diff = [c for c, a, b in zip(backend.COLUMNS, got.split(b","), want.split(b",")) if a != b]
                raise ValueError(f"{folder} row {i+1}, case {cases[i]} differs in {diff}")
        raise ValueError(f"mismatched result length or format at {folder}")
    logical, steps, peak = accounting(name, rows, folder, budget, k)
    record = dict(seconds=elapsed, logical_ticks=logical, logical_tps=logical / elapsed,
                  executed_ticks=steps, executed_tps=steps / elapsed, peak_explicit_bytes=peak,
                  result_sha256=sha256(payload).hexdigest())
    if name in STREAM:
        stats = json.loads((folder / "stream.json").read_bytes())
        device_sec = (stats["development_ms"] + stats["challenge_ms"]) / 1000
        packets = stats["generated_seed_ticks"]
        record.update(site_rng_calls=1024*(packets or steps),
                      transition_seconds=device_sec,
                      transition_tps=steps / device_sec if device_sec > 0 else None)
    if timed:
        record.update(device_peaks(folder))
    save(folder / "checked.json", record)
    print(f"{folder.name} K={k} {elapsed:.3f}s {logical / elapsed:,.0f} logical ticks/s "
          f"{steps / elapsed:,.0f} executed ticks/s {peak / MIB:.2f} MiB explicit", flush=True)
    return payload, record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new directory outside the campaign")
    p.add_argument("--device", type=int)
    p.add_argument("--width", type=int, default=4975)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--blocks", type=int, choices=[2, 3, 4], default=3)
    p.add_argument("--budget-mib", type=int, default=768, help="explicit allocation cap for stream variants")
    p.add_argument("--sweep-mib", nargs="+", type=int,
                   help="time each selected stream variant under these caps instead of --budget-mib")
    p.add_argument("--variants", nargs="+", choices=["baseline", "sprint", *STREAM],
                   default=["baseline", "sprint", "stream", "weather"],
                   help="timed names, first is comparison reference. Original controls always run.")
    p.add_argument("--build-only", metavar="sm_NN", help="compile without device access")
    args = p.parse_args()
    if not (1 <= args.width <= backend.MAX_WIDTH and 1 <= args.k <= 64
            and args.repeats > 0 and args.budget_mib > 0):
        p.error("expected width 1..8192, K 1..64, positive repeats and budget")
    budgets = tuple(dict.fromkeys(args.sweep_mib or [args.budget_mib]))
    if any(n < 1 or n > 65536 for n in budgets):
        p.error("budgets must be in 1..65536 MiB")
    names = tuple(dict.fromkeys(args.variants))
    if min(budgets) < 2 and any("-DSTREAM_WEATHER" in STREAM.get(n, ()) for n in names):
        p.error("shared site draws need at least 2 MiB for the K=64 controls")
    builds = tuple(dict.fromkeys(["baseline", *names]))
    # Compiler and control inputs are independent of budget. The maximum
    # fixture (18 rows, 6 distinct prefixes) uses less than 16 MiB including weather. Check
    # each distinct small-pool configuration separately, including splits.
    def variants(group, sizes):
        for name in group:
            if name in STREAM:
                for size in sizes:
                    label = f"{name}-{size}MiB" if len(budgets) > 1 else name
                    yield label, name, size
            else:
                yield name, name, 0
    timed = dict((label, (name, cap)) for label, name, cap in variants(names, budgets))
    labels = tuple(timed)
    root = args.out.expanduser().resolve()
    root.mkdir(parents=True)
    if args.build_only:
        compile_all(root, args.build_only, args.blocks, builds)
        print("Builds only", root / "build.json")
        return
    gpu = backend._select(args.device)
    idle(gpu["uuid"])
    save(root / "inputs.json", dict(gpu=gpu, width=args.width, repeats=args.repeats,
         k=args.k, budgets_mib=budgets, variants=names, timed=timed))
    engines = compile_all(root, "sm_" + gpu["compute_cap"].replace(".", ""), args.blocks, builds)

    def invoke(name, label, cases, k, expected=None, cap=budgets[0]):
        return run(root, engines, gpu, name, label, cases, k, cap, expected)

    # Reversed inputs, duplicate challenge, different challenge field, odd
    # tails, mating rule transition, every intervention and every law.
    controls = backend._controls(2417, 257)
    controls.extend(["3957669562 1 2 0 4019913137 2417 257", controls[1]])
    oracle, _ = invoke("baseline", "control", controls, 1)
    reverse = backend.HEADER + b"".join(oracle.splitlines(keepends=True)[:0:-1])
    archive = mission.historical()
    cases = [" ".join(line.split()[:7]) for line in archive]
    saved = backend.HEADER + ("\n".join(archive) + "\n").replace(" ", ",").encode("ascii")
    control_caps = tuple({min(x, 16): x for x in budgets}.values())
    for _, name, cap in variants(builds, control_caps):
        suffix = f"-{cap}MiB" if name in STREAM and len(budgets) > 1 else ""
        if name != "baseline":
            invoke(name, "control"+suffix, controls, 1, oracle, cap)
        invoke(name, "reverse"+suffix, controls[::-1], 64, reverse, cap)
        invoke(name, "historical"+suffix, cases, args.k, saved, cap)

    # Independent origins in the rehearsal range, production horizons and
    # all 13 conditions, including a partial final family for uneven widths.
    cases = list(mission.panel((args.width + 12) // 13, dry=True))[:args.width]
    expected = None
    rounds = []
    for i in range(args.repeats):
        timings = {}
        for label in (labels if i % 2 == 0 else labels[::-1]):
            name, cap = timed[label]
            prefix = f"round-{i:03d}" + (f"-{cap}MiB" if name in STREAM else "")
            expected, timings[label] = invoke(name, prefix, cases, args.k, expected, cap)
        rounds.append(timings)
        save(root / "rounds.json", rounds)
    summary = dict(reference=labels[0], historical_matches_per_runner=len(archive), rows_per_batch=len(cases),
                   identical_csv_sha256=sha256(expected).hexdigest())
    for name in labels:
        ratios = [r[labels[0]]["seconds"] / r[name]["seconds"] for r in rounds]
        result = dict(paired_speedups=ratios, median_speedup=median(ratios),
                      **{key: median(r[name][key] for r in rounds) for key in
                         ("seconds", "logical_ticks", "logical_tps", "executed_ticks", "executed_tps")})
        if "sprint" in names:
            result["paired_speedups_vs_sprint"] = [r["sprint"]["seconds"] / r[name]["seconds"]
                                                    for r in rounds]
        for key in ("peak_explicit_bytes", "sampled_device_mib", "sampled_temperature_c"):
            result[key] = max((r[name][key] for r in rounds if r[name][key] is not None), default=None)
        if timed[name][0] in STREAM:
            times = [r[name]["transition_tps"] for r in rounds if r[name]["transition_tps"] is not None]
            result["median_transition_tps"] = median(times) if times else None
            result["median_site_rng_calls"] = median(r[name]["site_rng_calls"] for r in rounds)
        summary[name] = result
    save(root / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
