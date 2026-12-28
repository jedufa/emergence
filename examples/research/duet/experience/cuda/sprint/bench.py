"""Build and compare Duet GPU runners on one idle GPU using rehearsal seeds."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import os
import subprocess
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backend
import mission
import build


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


def count_steps(payload, shared):
    # Infer physical work from the specified runner design. Neither extinct tails
    # nor copies of a shared development trajectory count as executed steps.
    prefixes = {}
    steps = 0
    for line in payload.splitlines()[1:]:
        r = dict(zip(backend.COLUMNS, map(int, line.split(b","))))
        key = r["seed"], r["mode"], r["prefix"]
        entry = r["dev_ticks"], r["entry_hash"]
        if not shared or key not in prefixes:
            steps += r["dev_ticks"]
        if prefixes.setdefault(key, entry) != entry:
            raise ValueError(f"inconsistent development for {key}")
        steps += r["live_ticks"]
    return steps


HERE = Path(__file__).resolve().parent
BASE = "cbb9169a610988e2e3ff441fc9e91b7e8f8e092ec0eeb1cf0a655ed762860ad0"
VARIANTS = {"baseline": [], "sharing": ["-DSPRINT_SHARE_ONLY"],
            "kernel": ["-DSPRINT_NO_SHARE"], "combined": []}


def sources():
    return dict(base=build.source_id(), sprint={
        f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(HERE.iterdir())
        if f.suffix in (".cu", ".cuh", ".py")
    })


def compile_all(root, target, blocks):
    snapshot = sources()
    if snapshot["base"] != BASE:
        raise ValueError("the frozen runner has changed, review before comparing")
    save(root / "sources.json", snapshot)
    baseline, _ = build.build(root / "baseline", target)
    engines = {"baseline": baseline}
    nvcc = build.compiler()
    lib = nvcc.parents[1] / "lib"
    extra = ["-L" + str(lib)] if (lib / "libcudart_static.a").exists() else []
    for name in ("sharing", "kernel", "combined"):
        folder = root / name
        folder.mkdir()
        engines[name] = folder / "duet-gpu"
        command = [nvcc, "-ccbin", os.getenv("CXX", "g++"), "-std=c++17", "-O3",
                   "-arch=" + target, "--extended-lambda", "--expt-relaxed-constexpr",
                   "-Xcompiler=-fno-strict-aliasing", "-Xptxas=-v",
                   f"-DSPRINT_MIN_BLOCKS={blocks}", *VARIANTS[name], HERE / "runner.cu",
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new directory outside the campaign")
    p.add_argument("--device", type=int)
    p.add_argument("--width", type=int, default=4975)
    p.add_argument("--repeats", type=int, default=2, help="complete four-way timing rounds")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--blocks", type=int, choices=[2, 3, 4], default=3,
                   help="compiler minimum blocks per SM, not measured occupancy")
    p.add_argument("--build-only", metavar="sm_NN", help="compile without device access")
    args = p.parse_args()
    if not (1 <= args.width <= backend.MAX_WIDTH and 1 <= args.k <= 64 and args.repeats > 0):
        p.error("expected width 1..8192, K 1..64 and positive repeats")

    root = args.out.expanduser().resolve()
    root.mkdir(parents=True)
    if args.build_only:
        compile_all(root, args.build_only, args.blocks)
        print("Builds only", root / "build.json")
        return
    gpu = backend._select(args.device)
    names = tuple(VARIANTS)
    save(root / "inputs.json", dict(gpu=gpu, width=args.width, repeats=args.repeats, k=args.k))
    engines = compile_all(root, "sm_" + gpu["compute_cap"].replace(".", ""), args.blocks)
    # No campaign directory or launcher is involved. Keep the hardware idle
    # until the production service has exited, including for a small run.
    busy = subprocess.check_output(["nvidia-smi", "-i", gpu["uuid"],
        "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
    if busy:
        raise RuntimeError("another compute process is active on the selected GPU")

    def run(name, label, cases, k, expected=None):
        folder = root / f"{label}-{name}"
        folder.mkdir()
        (folder / "cases.txt").write_text("\n".join(cases) + "\n")
        # Keep backend diagnostics local to this invocation on failure.
        exe = folder / "runner"
        exe.symlink_to(engines[name])
        session = backend.Session(exe, dict(gpu=gpu, width=len(cases)), len(cases), len(cases), k)
        payload = backend.run_batch(session, cases, 0)
        (folder / "results.csv").write_bytes(payload)
        stats = session.metadata["last_batch"]
        save(folder / "batch.json", stats)
        if len(stats["calls"]) != 1:
            raise RuntimeError(f"CUDA allocation forced a split at {folder}. Reduce --width")
        if expected is not None and payload != expected:
            for i, (got, want) in enumerate(zip(payload.splitlines()[1:], expected.splitlines()[1:])):
                if got != want:
                    diff = [c for c, a, b in zip(backend.COLUMNS, got.split(b","), want.split(b",")) if a != b]
                    raise ValueError(f"{folder} row {i + 1}, case {cases[i]} differs in {diff}")
            raise ValueError(f"mismatched result length or format at {folder}")
        elapsed = stats["elapsed_s"]
        logical = stats["world_ticks"]
        steps = count_steps(payload, name in ("combined", "sharing"))
        record = dict(seconds=elapsed, logical_ticks=logical, logical_tps=logical / elapsed,
                      inferred_steps=steps, inferred_steps_per_second=steps / elapsed,
                      result_sha256=sha256(payload).hexdigest())
        save(folder / "checked.json", record)
        print(f"{folder.name} K={k} {elapsed:.3f}s {logical / elapsed:,.0f} logical ticks/s "
              f"{steps / elapsed:,.0f} inferred steps/s", flush=True)
        return payload, record

    # Odd tails, all laws, reordered siblings, distinct challenge fields,
    # and identical inputs twice in one batch. No production seeds.
    controls = backend._controls(2417, 257)
    controls.extend(["3957669562 1 2 0 4019913137 2417 257", controls[1]])
    oracle, _ = run("baseline", "control", controls, 1)
    reverse = backend.HEADER + b"".join(oracle.splitlines(keepends=True)[:0:-1])
    archive = mission.historical()
    cases = [" ".join(line.split()[:7]) for line in archive]
    saved = backend.HEADER + ("\n".join(archive) + "\n").replace(" ", ",").encode("ascii")
    for name in names:
        if name != "baseline":
            run(name, "control", controls, 1, oracle)
        run(name, "reverse", controls[::-1], 64, reverse)
        run(name, "historical", cases, args.k, saved)

    # Every timed runner receives the same cases. Reverse the order in
    # alternating rounds to balance startup position and temperature trends.
    cases = list(mission.panel((args.width + 12) // 13, dry=True))[:args.width]
    expected = None
    rounds = []
    for i in range(args.repeats):
        timings = {}
        for name in (names if i % 2 == 0 else names[::-1]):
            expected, timings[name] = run(name, f"round-{i:03d}", cases, args.k, expected)
        rounds.append(timings)
    summary = dict(historical_matches_per_runner=len(archive), rows_per_batch=len(cases),
                   identical_csv_sha256=sha256(expected).hexdigest())
    for name in names:
        ratios = [r["baseline"]["seconds"] / r[name]["seconds"] for r in rounds]
        summary[name] = dict(paired_speedups=ratios, median_speedup=median(ratios),
            **{key: median(r[name][key] for r in rounds)
               for key in ("seconds", "logical_ticks", "logical_tps", "inferred_steps",
                           "inferred_steps_per_second")})
    save(root / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
