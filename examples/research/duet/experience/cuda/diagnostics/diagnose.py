"""Read-only live telemetry, bounded CUDA probes, repeatable idle comparisons and Nsight profiles."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
from collections import defaultdict
import signal
import statistics
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
CUDA = HERE.parent
REPO = CUDA.parents[4]
sys.path.insert(0, str(CUDA))
sys.path.insert(0, str(CUDA / "stream"))
import backend
import bench
import mission

MIB = 1 << 20
VARIANTS = ("baseline", "sprint", *bench.STREAM)
SERVICE = "emergence-duet-32768.service"
DEFAULT_CAMPAIGN = (Path(os.environ["DUET_CAMPAIGN_ROOT"])
                    if os.environ.get("DUET_CAMPAIGN_ROOT") else None)
FIELDS = ("memory.total", "memory.used", "memory.free", "utilization.gpu",
          "utilization.memory", "temperature.gpu", "clocks.sm", "clocks.mem",
          "power.draw", "pstate")
SECTIONS = ("SpeedOfLight", "Occupancy", "WarpStateStats", "MemoryWorkloadAnalysis",
            "InstructionStats", "SchedulerStats")


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def command(args, timeout=15):
    return subprocess.check_output(args, timeout=timeout, text=True, stderr=subprocess.STDOUT)


def number(value):
    try:
        n = float(value.strip().replace(",", ""))
        return n if math.isfinite(n) else None
    except (ValueError, AttributeError):
        return None


def stats(values):
    seq = [v for v in values if isinstance(v, (int, float))]
    return dict(n=len(seq), min=min(seq), median=statistics.median(seq), max=max(seq)) if seq else None


class Device:
    def __init__(self, index):
        self.info = backend._select(index)
        self.uuid = self.info["uuid"]
        self.fields = list(FIELDS)
        try:
            self.read()
        except subprocess.CalledProcessError:
            # Older driver versions can lack some fields. Probe individual
            # queries once, then use a single combined call per sample.
            self.fields = []
            for name in FIELDS:
                try:
                    self.query(name)
                    self.fields.append(name)
                except subprocess.CalledProcessError:
                    pass
            if not {"memory.free", "memory.used", "temperature.gpu"} <= set(self.fields):
                raise RuntimeError("essential GPU telemetry unavailable")

    def query(self, fields):
        return command(["nvidia-smi", "-i", self.uuid, "--query-gpu=" + fields,
                        "--format=csv,noheader,nounits"])

    def read(self):
        rows = list(csv.reader(io.StringIO(self.query(",".join(self.fields))), skipinitialspace=True))
        if len(rows) != 1 or len(rows[0]) != len(self.fields):
            raise RuntimeError("unexpected device telemetry")
        return {key: (value.strip() if key == "pstate" else number(value))
                for key, value in zip(self.fields, rows[0])}

    def compute_count(self):
        data = command(["nvidia-smi", "-i", self.uuid, "--query-compute-apps=pid",
                        "--format=csv,noheader,nounits"]).strip()
        if not data:
            return 0
        if not all(v.strip().isdigit() for v in data.splitlines()):
            raise RuntimeError("unrecognized compute-process query")
        return len(data.splitlines())


def read_campaign(root):
    if root is None or not (root / "status.json").is_file():
        return None
    d = json.loads((root / "status.json").read_bytes())
    # Only public-to-owner numeric progress fields, no PID, command line,
    # absolute paths or seeds. Source records remain on the host.
    return {k: d.get(k) for k in ("state", "completed", "total", "batches", "world_ticks",
                                   "batch_seconds", "world_ticks_per_second", "updated",
                                   "width", "k", "manifest")}


def receipt_metrics(root, count=3):
    if root is None or not (root / "chunks").is_dir():
        return []
    found = sorted(p for p in (root / "chunks").iterdir()
                   if re.fullmatch(r"[0-9]{12}-[0-9a-f]{64}", p.name) and p.is_dir())
    records = []
    for path in found[-count:]:
        raw = (path / "receipt.json").read_bytes()
        r = json.loads(raw)
        if path.name != f'{r["start"]:012d}-' + hashlib.sha256(raw).hexdigest():
            raise ValueError("receipt name/hash mismatch")
        data = (path / "results.csv").read_bytes()
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError("committed results hash mismatch")
        rows = list(csv.DictReader(io.StringIO(data.decode("ascii"))))
        if len(rows) != r["count"]:
            raise ValueError("receipt row count mismatch")
        totals = row_metrics([{k: int(v) for k, v in x.items()} for x in rows])
        ticks = totals["logical_ticks"]
        if ticks != r["last"]["world_ticks"]:
            raise ValueError("receipt world-tick mismatch")
        records.append(dict(start=r["start"], worlds=r["count"], committed_at=r["time"],
                            batch_seconds=r["seconds"], ticks_per_second=ticks/r["seconds"],
                            **totals))
    return records


def row_metrics(rows):
    dev = sum(r["dev_ticks"] for r in rows)
    live = sum(r["live_ticks"] for r in rows)
    dec = sum(r["dev_decisions"] for r in rows)
    post = sum(r["decisions"] for r in rows)
    return dict(logical_ticks=dev+live, dev_ticks=dev, challenge_ticks=live,
                decisions=dec+post, mean_active_agents_per_tick=(dec+post)/(dev+live),
                mean_development_agents=dec/dev if dev else None,
                mean_challenge_agents=post/live if live else None,
                births=sum(r["dev_births"]+r["births"] for r in rows),
                reached_challenge=sum(r["entry_active"]>0 for r in rows),
                alive_at_end=sum(r["active"]>0 for r in rows))


def guard(device, args, *, probe=False):
    sample = device.read()
    free, temp = sample.get("memory.free"), sample.get("temperature.gpu")
    if free is None or temp is None or temp >= backend.HOT:
        raise RuntimeError("GPU temperature/free memory unavailable or above start limit")
    if probe:
        # The context/driver overhead is not part of explicit buffers.
        # Leave extra headroom for the campaign's next allocation.
        if free < 2048:
            raise RuntimeError("probe deferred: less than 2 GiB free")
    else:
        status = read_campaign(args.campaign_root)
        if status and status["state"] in ("running", "checking"):
            raise RuntimeError("campaign still running/checking")
        if device.compute_count():
            raise RuntimeError("another compute process is active")
    if not probe and args.service:
        svc = subprocess.run(["systemctl", "--user", "is-active", args.service],
                             capture_output=True, text=True, timeout=10)
        if svc.stdout.strip() in ("active", "activating", "reloading"):
            status = read_campaign(args.campaign_root)
            # A oneshot service may remain active (exited) after completing.
            if not status or status["state"] != "complete":
                raise RuntimeError("campaign service active")


class Report:
    def __init__(self, root, mode, device):
        self.root = root
        self.data = dict(schema="emergence_duet_gpu_diagnostic_v1", mode=mode,
                         started_unix=time.time(), status="running",
                         source=bench.sources(), diagnostic_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), gpu={k: v for k, v in device.info.items()
                                                      if k not in ("uuid",)},
                         samples=[], measurements=[], profiles=[], notes=[])
        self.flush()

    def flush(self):
        save(self.root / "diagnostic.json", self.data)

    def finish(self, status):
        self.data["status"] = status
        self.data["ended_unix"] = time.time()
        self.flush()
        # A compact report for returning through ChatGPT. Raw binary/profile
        # logs and plans remain locally in the run folder.
        p = self.root / "diagnostic_return.zip"
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(self.root / "diagnostic.json", "diagnostic.json")
        print("REPORT", self.root / "diagnostic.json", "RETURN", p, flush=True)


def snapshot(device, args):
    return dict(unix=time.time(), device=device.read(),
                compute_processes=device.compute_count(),
                campaign=read_campaign(args.campaign_root))


def observe(device, args, report):
    end = time.monotonic() + args.seconds
    while True:
        report.data["samples"].append(snapshot(device, args))
        report.flush()
        if time.monotonic() >= end:
            break
        time.sleep(min(args.interval, max(0, end-time.monotonic())))
    report.data["recent_verified_receipts"] = receipt_metrics(args.campaign_root)
    report.data["telemetry_summary"] = {k: stats([r["device"].get(k) for r in report.data["samples"]])
                                         for k in device.fields if k != "pstate"}
    samples = [r for r in report.data["samples"] if r["campaign"]]
    if len(samples) >= 2:
        first, last = samples[0], samples[-1]
        a, b = first["campaign"], last["campaign"]
        if a["manifest"] == b["manifest"] and b["world_ticks"] >= a["world_ticks"]:
            report.data["observed_commit_delta"] = dict(worlds=b["completed"]-a["completed"],
                ticks=b["world_ticks"]-a["world_ticks"], window_seconds=last["unix"]-first["unix"],
                note="Commit boundaries only. In-flight work is omitted; use receipt rates for batch throughput.")


def stop_own_process(p):
    # A new process group contains only the diagnostic and its children.
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def run_child(cmd, folder, request, env, device, args, timeout, *, probe=False, profiled=False):
    folder.mkdir()
    (folder / "cases.txt").write_bytes(request)
    (folder / "command.json").write_text(json.dumps([str(i) for i in cmd])+"\n")
    samples = []
    with (folder / "stdout.txt").open("wb") as out, (folder / "stderr.txt").open("wb") as err, \
         (folder / "cases.txt").open("rb") as inp:
        start = time.monotonic()
        with subprocess.Popen(cmd, stdin=inp, stdout=out, stderr=err, env=env,
                              start_new_session=True) as p:
            try:
                while p.poll() is None:
                    left = timeout - (time.monotonic()-start)
                    if left <= 0:
                        raise TimeoutError("diagnostic child exceeded its time budget")
                    try:
                        p.wait(timeout=min(1., left))
                    except subprocess.TimeoutExpired:
                        sample = device.read()
                        samples.append(sample)
                        if not probe:
                            status = read_campaign(args.campaign_root)
                            if status and status["state"] in ("running", "checking"):
                                raise RuntimeError("campaign began while diagnostic was running")
                            if not profiled and device.compute_count()>1:
                                raise RuntimeError("unexpected concurrent compute context")
                        if sample.get("temperature.gpu") is None or sample["temperature.gpu"] >= backend.STOP:
                            raise RuntimeError("thermal stop")
                        if probe and (sample.get("memory.free") is None or sample["memory.free"] < 1024):
                            raise RuntimeError("probe free memory dropped below 1 GiB")
                elapsed = time.monotonic()-start
                if p.returncode:
                    raise RuntimeError(f"diagnostic child exited {p.returncode}")
            finally:
                stop_own_process(p)
                save(folder / "samples.json", samples)
    # Includes startup and transfer, excludes compilation/profiler replay
    # comparisons. Sampling can miss peaks for short-lived processes.
    return elapsed, samples


def environment(device, folder, name, cap):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device.uuid)
    env.pop("DUET_STREAM_BUDGET_MIB", None)
    env.pop("DUET_STREAM_STATS", None)
    if name in bench.STREAM:
        env.update(DUET_STREAM_BUDGET_MIB=str(cap), DUET_STREAM_STATS=str(folder/"stream.json"))
    return env


def cases_for(width, prefix, challenge, workload):
    if workload == "mixed":
        rows = list(mission.panel((width+12)//13, dry=True))[:width]
    else:
        # Select origins using recorded old lifetimes, never a new CPU run.
        with (CUDA.parent / "duplication/data/panel.csv").open(newline="") as f:
            history = list(csv.DictReader(f))
        by_seed = defaultdict(list)
        for r in history:
            by_seed[r["seed"]].append(int(r["active"]) > 0)
        seeds = [seed for seed, outcomes in by_seed.items() if len(outcomes)==3
                 and all(v==(workload=="survivor") for v in outcomes)]
        rows = []
        for seed in seeds:
            for mode in range(3):
                for law, action in [(0,0),(2,0),(0,4)]+([(0,1),(0,2)] if mode else []):
                    rows.append(f"{seed} {mode} {law} {action} {seed} 57600 14400")
            if len(rows) >= width:
                break
        if len(rows) < width:
            raise ValueError("not enough distinct recorded cases for workload")
        rows = rows[:width]
    return [" ".join(r.split()[:5]+[str(prefix),str(challenge)]) for r in rows]


def compare_rows(payload, oracle, rows, cases):
    if oracle is not None and payload != oracle:
        previous = oracle.splitlines()[1:]
        actual = payload.splitlines()[1:]
        for i, (new, old) in enumerate(zip(actual, previous)):
            if new != old:
                cols = [k for k,a,b in zip(backend.COLUMNS,new.split(b","),old.split(b",")) if a!=b]
                raise ValueError(f"result mismatch at index {i}: {cols}")
        raise ValueError("result byte/length mismatch")


def measure(device, args, report, engines, name, label, cases, k, cap, timeout, oracle=None, probe=False):
    guard(device, args, probe=probe)
    folder = report.root / label
    before = snapshot(device, args)
    # Check memory before even starting frozen baseline/sprint which don't
    # support a pool budget. Pool runners reserve their own 768 MiB too.
    estimate = len(cases)*502300/MIB if name in ("baseline","sprint") else cap
    if before["device"]["memory.free"] < estimate+768:
        raise RuntimeError("insufficient free memory for the requested case/cap")
    env = environment(device, folder, name, cap)
    elapsed,samples = run_child([str(engines[name]), "--k", str(k)], folder,
        ("\n".join(cases)+"\n").encode("ascii"),env,device,args,timeout,probe=probe)
    if not probe:
        guard(device,args)
    payload = backend.HEADER + (folder/"stdout.txt").read_bytes().replace(b" ",b",")
    (folder/"results.csv").write_bytes(payload)
    rows = backend._validate(cases,payload)
    compare_rows(payload,oracle,rows,cases)
    logical,executed,peak=bench.accounting(name,rows,folder,cap,k)
    record = dict(label=label,variant=name,width=len(cases),k=k,budget_mib=cap,
                  seconds=elapsed,logical_tps=logical/elapsed,executed_ticks=executed,
                  executed_tps=executed/elapsed,peak_explicit_bytes=peak,
                  output_sha256=hashlib.sha256(payload).hexdigest(),telemetry_samples=len(samples),
                  before=before,after=snapshot(device,args),contended=probe,**row_metrics(rows))
    record["sampled_gpu"] = {q: stats([s.get(q) for s in samples]) for q in device.fields if q!="pstate"}
    if name in bench.STREAM:
        raw = json.loads((folder/"stream.json").read_bytes())
        record["stream"] = raw
    report.data["measurements"].append(record)
    report.flush()
    print(label, round(elapsed,3), round(record["logical_tps"]), "logical ticks/s", flush=True)
    return payload,record


def compile_engines(device,args,report,names):
    root = report.root/"build"
    root.mkdir()
    result = bench.compile_all(root,"sm_"+device.info["compute_cap"].replace(".",""),3,tuple(dict.fromkeys(("baseline",*names))))
    report.data["build"] = json.loads((root/"build.json").read_bytes())
    original_log=(root/"baseline"/"compile.log").read_text(errors="replace").splitlines()
    report.data["compiler_versions"]=[line for line in original_log if
        line.startswith(("g++ (","gcc (","Cuda compilation tools,","Build cuda_"))]
    # Keep compiler resource evidence without retaining machine paths.
    report.data["ptxas_transition_resources"]={}
    for name in result:
        lines=(root/name/"compile.log").read_text(errors="replace").splitlines()
        resources=[]
        for i,line in enumerate(lines):
            if ("Function properties for" in line and
                ("advance_optimized_kernel" in line or "sprint_advance" in line)):
                resources.append([v.strip() for v in lines[i:i+3]])
        report.data["ptxas_transition_resources"][name]=resources
    report.flush()
    return result


def probe(device,args,report):
    # Explicit, active-but-small probe. At most 128 rows, 128+32 ticks
    # each, 128 MiB explicit cap and two 15-second child deadlines.
    guard(device,args,probe=True)
    engines=compile_engines(device,args,report,("baseline","all"))
    cases=cases_for(128,128,32,"mixed")
    expected=None
    for name in ("baseline","all"):
        expected,_=measure(device,args,report,engines,name,"probe-"+name,cases,32,128,15,
                            oracle=expected,probe=True)
    report.data["notes"].append("Contended, startup-sensitive engineering probe only. No ranking or speedup claim.")


def controls(device,args,report,engines):
    archive=mission.historical()
    saved=backend.HEADER+("\n".join(archive)+"\n").replace(" ",",").encode("ascii")
    cases=[" ".join(r.split()[:7]) for r in archive]
    short=backend._controls(2417,257)
    short.extend(["3957669562 1 2 0 4019913137 2417 257",short[1]])
    oracle=None
    for name in engines:
        oracle,_=measure(device,args,report,engines,name,"control-"+name,short,1,128,120,oracle)
        reverse=backend.HEADER+b"".join(oracle.splitlines(keepends=True)[:0:-1])
        measure(device,args,report,engines,name,"reverse-"+name,short[::-1],64,128,120,reverse)
        measure(device,args,report,engines,name,"archive-"+name,cases,32,128,240,saved)
    report.data["historical_matches_per_variant"]=18
    report.flush()


def matrix(device,args,report):
    guard(device,args)
    names=tuple(dict.fromkeys(("baseline",*args.variants)))
    engines=compile_engines(device,args,report,names)
    controls(device,args,report,engines)
    deadline=time.monotonic()+args.minutes*60
    # Two alternating paired rounds by default, all candidates at one
    # width/K for screen. User can specify several widths/Ks or caps.
    configs=[(name,cap) for name in names for cap in
             (args.budgets if name in bench.STREAM else [args.budgets[0]])]
    for width in args.widths:
        cases=cases_for(width,args.prefix,args.challenge,args.workload)
        for k in args.ks:
            oracle=None
            results=[]
            for rep in range(args.repeats):
                round_data=[]
                for name,cap in configs if rep%2==0 else configs[::-1]:
                    left=deadline-time.monotonic()
                    if left<5:
                        report.data["notes"].append("Matrix time budget reached; incomplete groups excluded from ratios.")
                        report.data["partial"]=True
                        report.flush()
                        return
                    label=f"w{width}-k{k}-r{rep}-{name}-{cap}m"
                    oracle,record=measure(device,args,report,engines,name,label,cases,k,cap,
                                           min(left,args.child_timeout),oracle)
                    round_data.append(record)
                results.append(round_data)
            reference="baseline"
            paired={}
            for name,cap in configs:
                key=f"{name}-{cap}m"
                a=[]
                for group in results:
                    base=next(q for q in group if q["variant"]==reference)
                    target=next(q for q in group if (q["variant"],q["budget_mib"])==(name,cap))
                    a.append(base["seconds"]/target["seconds"])
                paired[key]=dict(ratios=a,median=statistics.median(a))
            report.data.setdefault("comparisons",[]).append(dict(width=width,k=k,
                prefix=args.prefix,challenge=args.challenge,workload=args.workload,paired=paired))
            report.flush()


def parse_profile(path):
    if not path.exists():
        return []
    lines=path.read_text(errors="replace").splitlines()
    header=next((i for i,line in enumerate(lines) if '"Kernel Name"' in line and '"ID"' in line),None)
    if header is None:
        return []
    reader=csv.DictReader(lines[header:])
    rows=[]
    if "Metric Name" in reader.fieldnames and "Metric Value" in reader.fieldnames:
        for r in reader:
            if r.get("Metric Name"):
                rows.append(dict(kernel=r.get("Kernel Name"),metric=r["Metric Name"],
                                 unit=r.get("Metric Unit"),value=r.get("Metric Value")))
    else:
        # Raw wide CSV convention: metric names are columns, first data
        # row carries units. Numeric launch IDs distinguish metric values.
        units={}
        for r in reader:
            if not (r.get("ID") or "").isdigit():
                if not r.get("ID"):
                    units=r
                continue
            for key in reader.fieldnames:
                if "__" in key and r.get(key) not in (None,""):
                    rows.append(dict(kernel=r.get("Kernel Name"),metric=key,
                                     unit=units.get(key),value=r[key]))
    return rows


def profile(device,args,report):
    guard(device,args)
    ncu=shutil.which("ncu")
    if not ncu:
        report.data["partial"]=True
        report.data["notes"].append("Nsight Compute unavailable on PATH; no profiling attempted.")
        return
    try:
        version=command([ncu,"--version"])
        listing=command([ncu,"--list-sections"],30)
    except (subprocess.SubprocessError,OSError) as exc:
        report.data["partial"]=True
        report.data["notes"].append("Nsight Compute capability query failed: "+type(exc).__name__)
        return
    report.data["ncu_version"]=version.strip()
    (report.root/"ncu-sections.txt").write_text(listing)
    sections=[s for s in SECTIONS if re.search(r"\b"+s+r"\b",listing)]
    if not sections:
        report.data["partial"]=True
        report.data["notes"].append("No requested Nsight sections found.")
        return
    names=tuple(dict.fromkeys(("baseline",*args.variants)))
    engines=compile_engines(device,args,report,names)
    cases=cases_for(min(args.widths[0],512),128,64,"mixed")
    # Oracle uses the same workload unprofiled. This short case profiles
    # two transition dispatches; profiling times aren't benchmark timings.
    oracle,_=measure(device,args,report,engines,"baseline","profile-oracle",cases,32,256,60)
    for name in names:
        phases=("development","challenge","site_draw_generation") if "-DSTREAM_WEATHER" in bench.STREAM.get(name,()) else ("development","challenge")
        for phase in phases:
            guard(device,args)
            label=f"ncu-{name}-{phase}"
            folder=report.root/label
            # Baseline kernel is used for both phases. Specialized kernels
            # have distinct boolean template instantiations in the mangled name.
            regex="advance_optimized_kernel" if name=="baseline" else "sprint_advanceILb"+("1" if phase=="development" else "0")+"E"
            skip=1 if phase=="development" else (4 if name=="baseline" else 0)
            if phase=="site_draw_generation":
                regex,skip="forecast",1
            raw=folder/"metrics.csv"
            cmd=[ncu,"--clock-control","none","--cache-control","none","--replay-mode","kernel",
                 "--kernel-name-base","mangled","--kernel-name","regex:"+regex,
                 "--launch-skip",str(skip),"--launch-count","1","--csv","--page","raw",
                 "--log-file",str(raw),"--export",str(folder/"kernel")]
            for section in sections:
                cmd.extend(["--section",section])
            cmd.extend([str(engines[name]),"--k","32"])
            env=environment(device,folder,name,256)
            try:
                run_child(cmd,folder,("\n".join(cases)+"\n").encode(),env,device,args,
                          args.child_timeout,profiled=True)
                payload=backend.HEADER+(folder/"stdout.txt").read_bytes().replace(b" ",b",")
                rows=backend._validate(cases,payload)
                compare_rows(payload,oracle,rows,cases)
                metrics=parse_profile(raw)
                if not metrics:
                    raise ValueError("no parsed metrics")
                report.data["profiles"].append(dict(variant=name,phase=phase,status="ok",
                      sections=sections,metrics=metrics,verified_output_sha256=hashlib.sha256(payload).hexdigest()))
            except (subprocess.SubprocessError,RuntimeError,ValueError,OSError) as exc:
                diagnostic=" ".join((f.read_text(errors="replace")[-4096:] for f in
                                      (folder/"stderr.txt",raw) if f.is_file()))
                category=("performance_counter_permission" if "ERR_NVGPUCTRPERM" in diagnostic
                          else "no_metrics_or_tool_failure")
                # A permission error, unsupported metric or timeout must
                # never change clocks/permissions or become a zero metric.
                report.data["partial"]=True
                report.data["profiles"].append(dict(variant=name,phase=phase,
                    status="unavailable_or_failed",category=category,reason=type(exc).__name__+": "+str(exc),
                    raw_local=label))
                report.flush()
                if isinstance(exc,ValueError):
                    raise
                # Do not keep retrying profilers against a restricted GPU.
                return
            report.flush()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("observe","probe","matrix","profile"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--campaign-root",type=Path,default=DEFAULT_CAMPAIGN)
    p.add_argument("--service",default=SERVICE,help="empty string disables service check")
    p.add_argument("--device",type=int)
    p.add_argument("--seconds",type=int,default=120)
    p.add_argument("--interval",type=float,default=2)
    p.add_argument("--variants",nargs="+",choices=VARIANTS,default=["baseline","sprint","stream","all"])
    p.add_argument("--widths",nargs="+",type=int,default=[2048])
    p.add_argument("--ks",nargs="+",type=int,default=[32])
    p.add_argument("--budgets",nargs="+",type=int,default=[768])
    p.add_argument("--prefix",type=int,default=1024)
    p.add_argument("--challenge",type=int,default=256)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--minutes",type=float,default=30)
    p.add_argument("--child-timeout",type=float,default=180)
    p.add_argument("--workload",choices=("mixed","survivor","extinct"),default="mixed")
    args=p.parse_args()
    if not (1<=args.seconds<=3600 and args.interval>=1 and 1<=args.prefix<=57600
            and 1<=args.challenge<=14400 and 1<=args.repeats<=8 and args.minutes>0
            and args.child_timeout>0 and all(1<=n<=8192 for n in args.widths)
            and all(1<=n<=64 for n in args.ks) and all(2<=n<=4096 for n in args.budgets)):
        p.error("invalid size, time or K; runner supports K=1..64")
    for key in ("widths","ks","budgets","variants"):
        setattr(args,key,list(dict.fromkeys(getattr(args,key))))
    root=args.out.expanduser().resolve()
    if args.campaign_root is None:
        p.error("specify --campaign-root or set DUET_CAMPAIGN_ROOT")
    args.campaign_root=args.campaign_root.expanduser().resolve()
    if root==REPO or REPO in root.parents or root==args.campaign_root or args.campaign_root in root.parents:
        p.error("output must be outside repository and campaign")
    root.mkdir(parents=True)
    device=Device(args.device)
    report=Report(root,args.mode,device)
    try:
        globals()[args.mode](device,args,report)
        report.finish("partial" if report.data.get("partial") else "complete")
    except (Exception,KeyboardInterrupt) as exc:
        report.data["notes"].append(type(exc).__name__+": "+str(exc))
        report.finish("failed_or_deferred")
        raise


if __name__=="__main__":
    main()
