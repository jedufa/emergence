"""Screen on recorded survivor families, then verify finalists on the pinned 8,192-case panel."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
CUDA = HERE.parent
sys.path.insert(0, str(CUDA))
import backend
import build
import mission
from final.variants import VARIANTS
from stream import bench as stream
from diagnostics import diagnose as diag

# raw(1).zip, full-horizon/diagnostic.json from the owner's GTX 1660 Ti.
# Pin the original baseline + stream source inventory and the entire 43-column
# CSV. Never infer the oracle from whichever candidate happened to run first.
STRICT_SOURCES = "455b3cc7249358674245b0907fa4f04cf1a5e5b54cbac9613e53a43bf14aac83"
FULL_CSV = "d7e50b38945334493b38a566a4b4ef49b6c47cee2e055d24ab73ee1f3b2abeb9"
CAMPAIGN = diag.DEFAULT_CAMPAIGN
MIB = 1 << 20
K = 64
CONTROL = ("all", 768)


def digest(data):
    return sha256(data).hexdigest()


def sources():
    original = stream.sources()
    if digest(json.dumps(original, sort_keys=True).encode()) != STRICT_SOURCES:
        raise ValueError("baseline or stream source mismatch against measured 7.96x run")
    paths = [p for p in sorted(HERE.rglob("*")) if p.is_file() and
             p.suffix in (".py", ".cu", ".cuh", ".cpp", ".hpp", ".h")]
    paths.extend([Path(diag.__file__), CUDA.parent / "duplication/data/panel.csv"])
    return dict(reference=original, files={
        f.relative_to(CUDA.parent).as_posix(): digest(f.read_bytes()) for f in paths
    })


def resources(path, entry="sprint_advance"):
    # Keep raw ptxas lines too, as CUDA toolkit versions vary.
    text = path.read_text(errors="replace").splitlines()
    result = []
    for i, line in enumerate(text):
        if "Function properties for" not in line or entry not in line:
            continue
        chunk = [line.strip()]
        for following in text[i+1:i+8]:
            if "Function properties for" in following or "Compiling entry" in following:
                break
            chunk.append(following.strip())
            if "registers" in following:
                break
        fields = {}
        for label, pattern in (("registers", "registers"), ("shared_bytes", "bytes smem"),
                               ("spill_stores", "bytes spill stores"), ("spill_loads", "bytes spill loads"),
                               ("stack_bytes", "bytes stack frame")):
            match = re.search(r"(\d+) " + pattern, " ".join(chunk))
            if match:
                fields[label] = int(match[1])
        result.append(dict(raw=chunk, **fields))
    return result


def compile_engines(root, arch, names):
    snapshot = sources()
    root.mkdir()
    engines = stream.compile_all(root, arch, 3, ("baseline", "all"))
    nvcc = build.compiler()
    lib = nvcc.parents[1] / "lib"
    extra = ["-L" + str(lib)] if (lib / "libcudart_static.a").exists() else []
    for name in names:
        folder = root / name
        folder.mkdir()
        engines[name] = folder / "duet-gpu"
        command = [nvcc, "-ccbin", os.getenv("CXX", "g++"), "-std=c++17", "-O3",
                   "-arch=" + arch, "--extended-lambda", "--expt-relaxed-constexpr",
                   "-Xcompiler=-fno-strict-aliasing", "-Xptxas=-v", *VARIANTS[name],
                   HERE / "runner.cu", root / "baseline/host.o", *extra, "-o", engines[name]]
        with (folder / "compile.log").open("w") as log:
            print(*command, file=log, flush=True)
            print("Building", name, flush=True)
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    if sources() != snapshot:
        raise RuntimeError("source changed during build")
    build_log = (root / "baseline/compile.log").read_text(errors="replace")
    metadata = dict(arch=arch, flags={name: VARIANTS[name] for name in names},
                    compiler_versions=[line for line in build_log.splitlines()
                                       if line.startswith(("g++ (", "gcc (", "g++-13 (", "Cuda compilation tools,", "Build cuda_"))],
                    binary_sha256={name: digest(path.read_bytes()) for name, path in engines.items()},
                    resources={name: resources(path.parent / "compile.log",
                               "advance_optimized_kernel" if name=="baseline" else "sprint_advance")
                               for name, path in engines.items()})
    diag.save(root / "build.json", metadata)
    diag.save(root / "sources.json", snapshot)
    return engines, metadata


def accounting(name, rows, folder, cap, k):
    if name in ("baseline", "all"):
        return stream.accounting(name, rows, folder, cap, k)
    # Independently reconstruct work from output clocks. Per-slot hot scratch
    # is accounted separately from the site's packet and mapping allocation.
    roots = {}
    for r in rows:
        key = r["seed"], r["mode"], r["prefix"]
        entry = r["dev_ticks"], r["entry_hash"]
        if roots.setdefault(key, entry) != entry:
            raise ValueError("inconsistent development prefix")
    logical = sum(r["dev_ticks"] + r["live_ticks"] for r in rows)
    executed = sum(v[0] for v in roots.values()) + sum(r["live_ticks"] for r in rows)
    s = json.loads((folder / "stream.json").read_bytes())
    for key in ("executed_ticks", "development_roots", "terminal_readbacks", "extinct_siblings",
                "pool_slots", "pools", "launches", "transition_blocks", "generated_seed_ticks",
                "peak_explicit_bytes", "available_bytes", "reserve_bytes", "per_slot_extra_bytes",
                "weather_bytes"):
        if type(s.get(key)) is not int or s[key] < 0:
            raise ValueError(f"{name} invalid {key}")
    n = s["pool_slots"]
    seeds = len({r["seed"] for r in rows})
    packets = "-DSTREAM_WEATHER" in VARIANTS[name]
    weather = n*8 + min(n, seeds)*2048*k if packets else 0
    scratch = 32768 + (8192 if "-DFINAL_DEVICE_BOARD" in VARIANTS[name] else 0)
    peak = s["peak_explicit_bytes"]
    if (n < 2 or s["per_slot_extra_bytes"] != scratch or peak != n*(502300 + scratch) + weather
            or s["weather_bytes"] != weather or peak > cap*MIB
            or s["reserve_bytes"] < 768*MIB or peak + s["reserve_bytes"] > s["available_bytes"]):
        raise ValueError(f"{name} invalid memory accounting")
    if (s["development_roots"] != len(roots) or s["executed_ticks"] != executed
            or s["terminal_readbacks"] + s["extinct_siblings"] != len(rows)
            or not s["pools"] or not s["launches"] or not s["transition_blocks"]
            or (s["generated_seed_ticks"] > 0) != packets
            or s["generated_seed_ticks"] > s["transition_blocks"]*k):
        raise ValueError(f"{name} invalid work accounting")
    return logical, executed, peak


def physical_metrics(rows, stats, executed):
    # The 13 observations per seed share three roots with unequal family sizes.
    # Measure physical density and phase rates on the work actually performed.
    roots = {}
    for r in rows:
        key = r["seed"], r["mode"], r["prefix"]
        costs = r["dev_ticks"], r["dev_decisions"], r["dev_births"]
        if roots.setdefault(key, costs) != costs:
            raise ValueError("inconsistent development cost")
    dev, agents, births = map(sum, zip(*roots.values()))
    challenge = executed - dev
    if challenge != sum(r["live_ticks"] for r in rows):
        raise ValueError("inconsistent challenge cost")
    dev_ms, challenge_ms = stats["development_ms"], stats["challenge_ms"]
    if (not math.isfinite(dev_ms) or dev_ms <= 0 or not math.isfinite(challenge_ms)
            or challenge_ms < 0 or (challenge and not challenge_ms)):
        raise ValueError("invalid CUDA event time")
    seconds = (dev_ms + challenge_ms)/1000
    return dict(transition_seconds=seconds, transition_tps=executed/seconds,
                physical_dev_ticks=dev, physical_dev_births=births,
                physical_mean_dev_agents=agents/dev, physical_dev_tps=dev*1000/dev_ms,
                physical_challenge_tps=challenge*1000/challenge_ms if challenge else None)


def run_trial(report, args, device, engines, label, name, cap, cases, k, oracle=None, pinned=None):
    diag.guard(device, args)
    folder = report.root / label
    before = diag.snapshot(device, args)
    needed = len(cases)*502300/MIB if name == "baseline" else cap
    if before["device"]["memory.free"] < needed + 768:
        raise RuntimeError(f"insufficient free VRAM for {label}")
    if digest(engines[name].read_bytes()) != report.data["build"]["binary_sha256"][name]:
        raise RuntimeError(f"binary changed for {name}")
    env = diag.environment(device, folder, "baseline" if name == "baseline" else "all", cap)
    request = ("\n".join(cases)+"\n").encode("ascii")
    report.data["pending"] = label
    report.flush()
    elapsed, samples = diag.run_child([str(engines[name]), "--k", str(k)], folder, request,
                                      env, device, args, args.child_timeout)
    diag.guard(device, args)
    payload = backend.HEADER + (folder / "stdout.txt").read_bytes().replace(b" ", b",")
    (folder / "results.csv").write_bytes(payload)
    rows = backend._validate(cases, payload)
    diag.compare_rows(payload, oracle, rows, cases)
    if pinned and digest(payload) != pinned:
        raise ValueError(f"{label} CSV hash differs from frozen baseline")
    logical, executed, peak = accounting(name, rows, folder, cap, k)
    record = dict(label=label, variant=name, budget_mib=cap, width=len(cases), k=k,
                  plan_sha256=digest(request), output_sha256=digest(payload), seconds=elapsed,
                  executed_ticks=executed, executed_tps=executed/elapsed, logical_tps=logical/elapsed,
                  peak_explicit_bytes=peak, before=before, after=diag.snapshot(device, args),
                  sampled_gpu={key: diag.stats([s.get(key) for s in samples])
                               for key in device.fields if key != "pstate"}, **diag.row_metrics(rows))
    if name != "baseline":
        stats = json.loads((folder / "stream.json").read_bytes())
        record.update(stream=stats, **physical_metrics(rows, stats, executed))
        if name != "all":
            for phase in ("development","challenge"):
                blocks = stats[phase+"_blocks_per_sm"]
                capacity = blocks*stats["threads_per_block"]/stats["threads_per_sm"]
                if not 0 < capacity <= 1:
                    raise ValueError("invalid occupancy prediction")
                record[phase+"_theoretical_occupancy"] = capacity
    report.data["measurements"].append(record)
    report.data.pop("pending")
    report.flush()
    print(f"{label} {elapsed:.3f}s {executed/elapsed:,.0f} executed ticks/s "
          f"{logical/elapsed:,.0f} logical ticks/s {peak/MIB:.1f} MiB", flush=True)
    return payload, record


def controls(run, names):
    saved = mission.historical()
    archive = backend.HEADER + ("\n".join(saved)+"\n").replace(" ", ",").encode("ascii")
    historical = [" ".join(r.split()[:7]) for r in saved]
    short = backend._controls(2417, 257)
    short.extend(["3957669562 1 2 0 4019913137 2417 257", short[1]])
    oracle = None
    for name in names:
        oracle, _ = run("control-"+name, name, 128, short, 1, oracle)
        reverse = backend.HEADER + b"".join(oracle.splitlines(keepends=True)[:0:-1])
        # A tiny budget also exercises pool splitting and challenge windows.
        run("reverse-"+name, name, 3, short[::-1], 64, reverse)
        run("archive-"+name, name, 128, historical, 32, archive)


def compare(run, stage, configs, cases, repeats, pinned=None):
    configs = list(dict.fromkeys([CONTROL, *configs]))
    rounds = []
    oracle = None
    for rep in range(repeats):
        batch = {}
        for name, cap in (configs if rep % 2 == 0 else configs[::-1]):
            label = f"{stage}-r{rep}-{name}-{cap}m"
            oracle, batch[name, cap] = run(label, name, cap, cases, K, oracle, pinned)
        rounds.append(batch)
    summary = []
    for cfg in configs:
        series = [r[cfg] for r in rounds]
        seconds = [r["seconds"] for r in series]
        ratios = [r[CONTROL]["seconds"]/r[cfg]["seconds"] for r in rounds]
        item = dict(variant=cfg[0], budget_mib=cfg[1], seconds=median(seconds), samples_s=seconds,
                    paired_vs_all=ratios, median_vs_all=median(ratios),
                    executed_tps=median(r["executed_tps"] for r in series),
                    logical_tps=median(r["logical_tps"] for r in series),
                    peak_explicit_bytes=max(r["peak_explicit_bytes"] for r in series))
        if ("baseline", 0) in configs:
            item["paired_vs_baseline"] = [r["baseline", 0]["seconds"]/r[cfg]["seconds"] for r in rounds]
        summary.append(item)
    return sorted(summary, key=lambda x: x["seconds"])


def residency_leaders(report):
    # The runtime can report fewer blocks than the compile target. Group
    # candidates by the actual prediction and use dense median wall time.
    rows = report.data["comparisons"]["dense"]
    leaders = {}
    for q in rows:
        name = q["variant"]
        if name == "all":
            continue
        limits = {m["stream"]["development_blocks_per_sm"]
                  for m in report.data["measurements"]
                  if m["label"].startswith("dense-") and m["variant"] == name}
        if len(limits) != 1:
            raise ValueError(f"{name} missing or inconsistent residency")
        leaders.setdefault(str(limits.pop()), name)
    return leaders


def experiment(run, report, args):
    controls(run, ["baseline", "all", *args.variants])
    report.data["historical_matches_per_variant"] = 18
    table = report.data["comparisons"]
    dense = diag.cases_for(1638, 16384, 1024, "survivor")
    table["dense"] = compare(run, "dense", [(v, 768) for v in args.variants], dense, args.repeats)
    finalists = [q["variant"] for q in table["dense"] if q["variant"] != "all"][:args.finalists]
    confirm_mode = getattr(args, "confirm", False)
    if confirm_mode:
        leaders = report.data["residency_leaders"] = residency_leaders(report)
        finalists = list(dict.fromkeys([*finalists, *leaders.values()]))
    report.data["finalists"] = finalists
    report.flush()
    # Test if extra pool capacity helps at the original batch width. Keep
    # 768 MiB in the long comparison even if the screen prefers another cap.
    mixed = diag.cases_for(8192, 8192, 2048, "mixed")
    capacity = [(name, cap) for name in ("all", finalists[0]) for cap in args.budgets]
    table["capacity"] = compare(run, "capacity", capacity, mixed, args.repeats)
    best = next(q for q in table["capacity"] if q["variant"] == finalists[0])
    report.flush()
    if args.screen_only:
        return
    full = diag.cases_for(8192, 57600, 14400, "mixed")
    configs = [(v, 768) for v in finalists] + [(finalists[0], best["budget_mib"])]
    old_best = next(q for q in table["capacity"] if q["variant"] == "all")
    configs.extend([("all", old_best["budget_mib"]), ("all", best["budget_mib"])])
    if args.fresh_baseline:
        configs.append(("baseline", 0))
    table["full"] = compare(run, "full", configs, full, args.repeats, FULL_CSV)
    report.data["winner"] = table["full"][0]
    report.flush()


def confirm(run, report, args):
    # Freeze the candidate before testing untouched rehearsal origins.
    # Skip the entire partially used 631st family of the tuning panel.
    full = report.data["comparisons"]["full"]
    candidate = next(q for q in full if q["variant"] not in ("all", "baseline"))
    config = candidate["variant"], candidate["budget_mib"]
    control = next(q for q in full if q["variant"] == "all")
    tuned_cap = control["budget_mib"]
    report.data["selected_before_confirmation"] = dict(variant=config[0], budget_mib=config[1],
                                                       tuned_all_budget_mib=tuned_cap)
    report.flush()
    holdout = list(mission.panel(1261, dry=True))[631*13:]
    controls = [("all", tuned_cap), ("all", config[1])]
    results = compare(run, "confirmation", [*controls, config], holdout, args.repeats)
    report.data["comparisons"]["confirmation"] = results
    frozen = next(q for q in results if q["variant"]==config[0])
    pairs = candidate["paired_vs_all"]+frozen["paired_vs_all"]
    def paired(panel, cap):
        before = next(q for q in panel if q["variant"] == "all" and q["budget_mib"] == cap)
        after = next(q for q in panel if (q["variant"], q["budget_mib"]) == config)
        return [a/b for a,b in zip(before["samples_s"], after["samples_s"])]
    tuned = paired(full, tuned_cap) + paired(results, tuned_cap)
    same = paired(full, config[1]) + paired(results, config[1])
    # No automatic replacement. Show each comparison even when gains are tiny.
    report.data["assessment"] = dict(
        faster_every_pair=all(r>1 for r in pairs+tuned+same),
        slowest_ratio_vs_all=min(pairs+tuned+same),
        paired_vs_tuned_all=tuned, paired_vs_same_budget_all=same,
        full_median_ratio_vs_all=candidate["median_vs_all"],
        confirmation_median_ratio_vs_all=frozen["median_vs_all"],
        full_10x_every_pair=(all(r>=10 for r in candidate["paired_vs_baseline"])
                             if "paired_vs_baseline" in candidate else None))
    report.flush()


def matching_kernel(name, bit):
    # NCU filters on mangled names but can export a demangled label.
    return any(s in (name or "") for s in (
        f"sprint_advanceILb{bit}E", f"sprint_advance<(bool){bit}>",
        f"sprint_advance<{str(bool(bit)).lower()}>", f"sprint_advance<{bit}>"))


def profile_accounting(report, name, rows, folder, plan_sha256, output_sha256):
    # Some profiler wrappers drop DUET_STREAM_STATS. A complete matching CSV
    # remains mandatory. Only a genuinely absent profile sidecar is optional.
    path = folder / "stream.json"
    try:
        path.stat()
    except FileNotFoundError:
        info = dict(stats_unavailable=True, pool_count_verified=False, pool_count=None)
        for trial in report.data["measurements"]:
            if (trial["label"] == f"dense-r0-{name}-768m" and trial["variant"] == name
                    and trial["budget_mib"] == 768 and trial["k"] == K
                    and trial["plan_sha256"] == plan_sha256
                    and trial["output_sha256"] == output_sha256):
                info.update(inferred_pool_count=trial["stream"]["pools"],
                            inferred_from=trial["label"])
                break
        return info
    accounting(name, rows, folder, 768, K)
    stats = json.loads(path.read_bytes())
    if stats["pools"] != 1:
        raise RuntimeError("dense profiling requires a single root pool")
    return dict(stats_unavailable=False, pool_count_verified=True, pool_count=1)


def profiles(report, args, device, engines):
    # Profile exactly one launch after 12,288 completed development ticks.
    # A single pool holds all 378 roots at this cap on every configuration.
    import shutil
    ncu = shutil.which("ncu")
    data = report.data["dense_profile"] = {"status": "starting", "launches": []}
    if not ncu:
        data["status"] = "ncu_unavailable"
        return
    try:
        data["version"] = diag.command([ncu, "--version"]).strip()
        listing = diag.command([ncu, "--list-sections"], 30)
    except (OSError, subprocess.SubprocessError) as exc:
        data["status"] = "query_failed_"+type(exc).__name__
        return
    sections = [v for v in diag.SECTIONS if re.search(r"\b"+v+r"\b", listing)]
    if not sections:
        data["status"] = "sections_unavailable"
        return
    table = report.data["comparisons"]
    best = next(q["variant"] for q in table.get("full", table["dense"])
                if q["variant"] not in ("all", "baseline"))
    leaders = report.data.get("residency_leaders", {})
    names = list(dict.fromkeys(["all", best, *leaders.values(),
                                *[n for n in ("four", "local4") if n in engines]]))
    cases = diag.cases_for(1638, 16384, 1024, "survivor")
    request = ("\n".join(cases)+"\n").encode()
    oracle = (report.root / "dense-r0-all-768m" / "results.csv").read_bytes()
    record = next(m for m in report.data["measurements"] if m["label"]=="dense-r0-all-768m")
    if digest(request)!=record["plan_sha256"] or digest(oracle)!=record["output_sha256"]:
        raise ValueError("dense oracle or plan changed")
    for name in names:
        if digest(engines[name].read_bytes())!=report.data["build"]["binary_sha256"][name]:
            raise RuntimeError("profiling binary changed")
        for phase, bit, skip in [("development",1,192), ("challenge",0,0)]:
            if phase=="challenge" and name not in ("all",best):
                continue
            diag.guard(device,args)
            folder = report.root / ("profile-"+name+"-"+phase)
            raw = folder / "metrics.csv"
            pattern = f"sprint_advanceILb{bit}E"
            cmd = [ncu,"--clock-control","none","--cache-control","none","--replay-mode","kernel",
                   "--kernel-name-base","mangled","--kernel-name","regex:"+pattern,
                   "--launch-skip",str(skip),"--launch-count","1","--csv","--page","raw",
                   "--log-file",str(raw),"--export",str(folder/"kernel")]
            for section in sections:
                cmd.extend(["--section",section])
            cmd.extend([str(engines[name]), "--k", str(K)])
            env = diag.environment(device,folder,"all",768)
            data["pending"] = folder.name
            report.flush()
            try:
                diag.run_child(cmd,folder,request,env,device,args,args.child_timeout,profiled=True)
            except RuntimeError as exc:
                diagnostic = " ".join(f.read_text(errors="replace")[-4096:] for f in
                                      (folder/"stderr.txt", raw) if f.is_file())
                if "ERR_NVGPUCTRPERM" in diagnostic and "child exited" in str(exc):
                    data["status"] = "counters_unavailable"
                    return
                raise
            diag.guard(device,args)
            payload = backend.HEADER+(folder/"stdout.txt").read_bytes().replace(b" ",b",")
            rows = backend._validate(cases,payload)
            diag.compare_rows(payload,oracle,rows,cases)
            evidence = profile_accounting(report, name, rows, folder, digest(request), digest(payload))
            metrics = diag.parse_profile(raw)
            if not metrics or any(not matching_kernel(m["kernel"],bit) for m in metrics):
                data["status"] = "missing_or_unexpected_metrics"
                return
            data["launches"].append(dict(variant=name,phase=phase,skip=skip,sections=sections,
                                         output_sha256=digest(payload),metrics=metrics,**evidence))
            data.pop("pending")
            report.flush()
    data["status"] = "complete"


def campaign_root(path):
    base = path.expanduser().resolve()
    found = [p for p in (base, base / "run") if (p / "status.json").is_file()]
    if len(found) != 1:
        raise ValueError("specify --campaign-root pointing to the production directory with status.json")
    root = found[0].resolve()
    state = diag.read_campaign(root)["state"]
    if state not in ("paused", "complete"):
        raise RuntimeError(f"campaign is {state!r}, GPU run deferred")
    return root


class Report:
    def __init__(self, root, args):
        self.root = root
        self.data = dict(schema="duet_final_benchmark_v1", status="running", started_unix=time.time(),
                         variants=args.variants, comparisons={}, measurements=[], pinned_full_csv=FULL_CSV)

    def flush(self):
        diag.save(self.root / "diagnostic.json", self.data)

    def finish(self, status):
        self.data.update(status=status, ended_unix=time.time())
        self.flush()
        out = self.root / "diagnostic_return.zip"
        with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as z:
            z.write(self.root / "diagnostic.json", "diagnostic.json")
        print(status, out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build-only", metavar="sm_NN")
    parser.add_argument("--device", type=int)
    parser.add_argument("--campaign-root", type=Path, default=CAMPAIGN)
    parser.add_argument("--service", default=diag.SERVICE)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--profile", action="store_true", help="collect separate dense Nsight launches")
    parser.add_argument("--confirm", action="store_true", help="test the selected candidate on 630 new engineering origins")
    parser.add_argument("--fresh-baseline", action="store_true")
    parser.add_argument("--finalists", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--budgets", type=int, nargs="+", default=[384, 768, 1536, 2304])
    parser.add_argument("--child-timeout", type=int, default=1200)
    args = parser.parse_args()
    args.variants = list(dict.fromkeys(args.variants))
    args.budgets = list(dict.fromkeys([768, *args.budgets]))
    if (not args.variants or args.finalists < 1 or not 2 <= args.repeats <= 8 or args.child_timeout < 1
            or not all(2 <= cap <= 4096 for cap in args.budgets)):
        parser.error("require candidates, positive finalists and timeout, 2..8 repeats, caps 2..4096 MiB")
    if args.screen_only and args.confirm:
        parser.error("--confirm requires full comparison")
    if args.build_only and (args.profile or args.confirm):
        parser.error("build-only cannot profile or confirm")
    if args.screen_only and args.fresh_baseline:
        parser.error("--fresh-baseline applies only to the full comparison")
    root = args.out.expanduser().resolve()
    if not args.build_only and args.campaign_root is None:
        parser.error("specify --campaign-root or set DUET_CAMPAIGN_ROOT")
    for path in (build.ROOT, CAMPAIGN, args.campaign_root):
        if path is None:
            continue
        protected = path.expanduser().resolve()
        if root == protected or protected in root.parents:
            parser.error("output must be outside the repository and production campaign")
    root.mkdir(parents=True)
    report = Report(root, args)
    report.data["options"] = {key: getattr(args, key) for key in
                              ("repeats", "finalists", "budgets", "screen_only",
                               "fresh_baseline", "build_only", "child_timeout", "profile", "confirm")}
    try:
        report.data["sources"] = sources()
        arch = args.build_only
        if not arch:
            args.campaign_root = campaign_root(args.campaign_root)
            device = diag.Device(args.device)
            diag.guard(device, args)
            report.data["gpu"] = {k: v for k, v in device.info.items() if k != "uuid"}
            arch = "sm_" + device.info["compute_cap"].replace(".", "")
        report.flush()
        engines, report.data["build"] = compile_engines(root / "build", arch, args.variants)
        report.flush()
        if not args.build_only:
            def trial(*a):
                return run_trial(report, args, device, engines, *a)
            experiment(trial, report, args)
            if args.confirm:
                confirm(trial, report, args)
            if args.profile:
                profiles(report, args, device, engines)
            if args.campaign_root != campaign_root(args.campaign_root):
                raise RuntimeError("production campaign root changed")
        if sources() != report.data["sources"]:
            raise RuntimeError("source changed during benchmark")
    except (Exception, KeyboardInterrupt) as exc:
        report.data["error"] = f"{type(exc).__name__}: {exc}"
        report.finish("failed_or_deferred")
        raise
    report.finish("build_only" if args.build_only else "screen_only" if args.screen_only else "complete")
    if "winner" in report.data:
        print(json.dumps(report.data["winner"], indent=2))


if __name__ == "__main__":
    main()
