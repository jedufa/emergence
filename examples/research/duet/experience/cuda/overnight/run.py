"""Frozen, time-bounded, CUDA-only Duet science compendium."""
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import backend
import build
import campaign
import production
if __package__:
    from . import amend
else:
    import amend

N = 4096
ROUNDS = 256
STAGES = ("A14", "A28", "A57", "B", "C")
PREFIX = {"A14": 14400, "A28": 28800, "A57": 57600, "B": 57600, "C": 57600}
BASE = {"A": 1900000000, "B": 1910000000, "C": 1920000000}
FIELDS = (1930000000, 1940000000, 1950000000)
WIDTH = {"A14": 6, "A28": 6, "A57": 6, "B": 36, "C": 40}
COLUMNS = backend.COLUMNS
# The scheduler handles one design per process. Original plans remain valid
# for auditing. Activation requires an explicitly amended local inventory.
_REMAP = {}
_RECIPE = None


def resolve(key):
    return _REMAP.get(key, key)


def _set_assignment(record=None):
    global _REMAP, _RECIPE
    _REMAP = amend.validate_frozen(record) if record is not None else {}
    _RECIPE = record



def order(wave):
    # Rotate first priority without changing the registered arms or founder bands.
    groups = [STAGES[:3], ("B",), ("C",)]
    return sum(groups[wave % 3:] + groups[:wave % 3], ())


def cases(wave, stage, n=None):
    n = N if n is None else n
    if not 0 <= wave < ROUNDS or not 1 <= n <= N or stage not in STAGES:
        raise ValueError("outside registered design")
    for i in range(wave*N, wave*N+n):
        seed = resolve(BASE[stage[0]] + i)
        if stage.startswith("A"):
            arms = [(m, 0, a, seed) for m in range(3) for a in (0, 4)]
        elif stage == "B":
            arms = [(m, 0, a, f) for m in range(3)
                    for f in (seed, resolve(FIELDS[0]+i), resolve(FIELDS[1]+i))
                    for a in ((0, 4) if not m else (0, 1, 2, 3, 4))]
        else:
            arms = [(m, l, a, resolve(FIELDS[2]+i)) for m in range(3)
                    for l in range(5) for a in ((0, 4) if not m else (0, 4, 1))]
        for m, l, a, f in arms:
            yield f"{seed} {m} {l} {a} {f} {PREFIX[stage]} 14400"


def plan_bytes(wave, stage):
    return ("\n".join(cases(wave, stage))+"\n").encode("ascii")


def reserve_check(inventory=None):
    """Reject every overlap unless a frozen replacement matches a complete new check."""
    _set_assignment()
    if (*BASE.values(), *FIELDS) != amend.BANDS or N*ROUNDS != amend.SPAN:
        raise ValueError("amendment design drift")
    if inventory is None:
        private = os.environ.get("DUET_PRIVATE_RESERVATIONS")
        inventory = amend.read(Path(private)) if private else {"identifiers": []}
    amend.admit(inventory, amend.public())
    _set_assignment(inventory.get(amend.KEY))


def freeze():
    frozen = dict(schema=1, n=N, rounds=ROUNDS, stages=STAGES, prefix=PREFIX,
                  base=BASE, fields=FIELDS, widths=WIDTH, source=production.source_id(),
                  design=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if _RECIPE is not None:
        frozen.update(schema=2, amendment=_RECIPE,
                      amendment_sha256=hashlib.sha256(amend.encode(_RECIPE)).hexdigest(),
                      planner_sha256=hashlib.sha256(Path(amend.__file__).read_bytes()).hexdigest())
    return frozen


def require_design(path):
    if read(path) != json.loads(campaign.encode(freeze())):
        raise ValueError("prepared overnight assignment or source changed")


def read(path):
    return json.loads(path.read_bytes())


def save(path, record, replace=False):
    campaign.publish_file(path, campaign.encode(record), replace=replace)


def ensure_plan(path, wave, stage):
    data = plan_bytes(wave, stage)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"plan changed: {path}")
    else:
        campaign.publish_file(path, data)


def command(root, *args):
    return [sys.executable, "-BS", str(HERE.parent/"production.py"), "--root", str(root), *map(str, args)]


def verify(root):
    return json.loads(subprocess.check_output(command(root, "--verify")))


def rows(root):
    for folder in sorted((root/"chunks").glob("*")):
        if not folder.name.startswith(".pending-"):
            with (folder/"results.csv").open(newline="") as stream:
                for r in csv.DictReader(stream):
                    yield {k: int(v) for k, v in r.items()}


def groups(root, wave, stage):
    """Only complete matched founders; preserve an incomplete tail in raw evidence."""
    expected = iter(cases(wave, stage))
    width = WIDTH[stage]
    for _, rr in itertools.groupby(rows(root), key=lambda r: r["seed"]):
        group = list(rr)
        for r in group:
            if " ".join(str(r[k]) for k in backend.INPUT) != next(expected):
                raise ValueError("unexpected analysis assignment")
        if len(group) < width:
            return
        if len(group) != width:
            raise ValueError("duplicate or oversized founder")
        fingerprints = {}
        for r in group:
            p = tuple(r[k] for k in ("dev_ticks", "entry_hash", "entry_active",
                                      "width", "deep", "carriers", "marks"))
            if fingerprints.setdefault(r["mode"], p) != p:
                raise ValueError("development fork differs across conditions")
        yield group


def arm(r, stage):
    field = 0 if r["field"] == r["seed"] else (
        1 if stage == "B" and r["field"] < FIELDS[1] else 2 if stage == "B" else 3)
    return (r["mode"], r["law"], r["intervention"], field)


def count_pair(counter, a, b):
    # First arm relative to second; all founders (including early extinctions).
    counter["gain" if a and not b else "loss" if b and not a else
            "both" if a else "neither"] += 1


def analyze(root, wave, stage):
    metrics = defaultdict(Counter)
    pairs = defaultdict(Counter)
    candidates = []
    n = 0
    for group in groups(root, wave, stage):
        n += 1
        table = {arm(r, stage): bool(r["active"]) for r in group}
        for r in group:
            key = arm(r, stage)
            c = metrics[str(key)]
            c.update(assigned=1, entered=int(r["entry_active"] > 0),
                     survived=int(r["active"] > 0), marked=int(r["marks"] > 0),
                     deep=int(r["deep"] > 0), entry_agents=r["entry_active"],
                     final_agents=r["active"], marks=r["marks"])
        for key, outcome in table.items():
            m, l, a, f = key
            if a:
                count_pair(pairs[f"{key} vs intact"], outcome, table[m,l,0,f])
            if not a and m:
                count_pair(pairs[f"{key} vs blank"], outcome, table[0,l,0,f])
            if not a and m == 1:
                count_pair(pairs[f"{key} vs random"], outcome, table[2,l,0,f])
            if stage == "C" and l and not a:
                count_pair(pairs[f"{key} vs whole"], outcome, table[m,0,0,f])
        if stage == "C":
            for m in range(3):
                for l in range(1, 5):
                    # Founder-level interaction: does the lag effect differ
                    # between a transmission law and whole-strand inheritance?
                    delta = (int(table[m,l,4,3])-int(table[m,l,0,3])
                             -int(table[m,0,4,3])+int(table[m,0,0,3]))
                    pairs[f"mode {m}, law {l}: lag interaction"][str(delta)] += 1
        if stage == "B":
            rob = {m: all(table[m,0,0,f] for f in range(3)) for m in range(3)}
            count_pair(pairs["robust copy vs blank"], rob[1], rob[0])
            count_pair(pairs["robust copy vs random"], rob[1], rob[2])
            for m in range(3):
                robust = rob[m]
                metrics[f"robust mode {m}"]["assigned"] += 1
                metrics[f"robust mode {m}"]["survived"] += int(robust)
                count_pair(pairs[f"mode {m}: novel1 vs home"], table[m,0,0,1], table[m,0,0,0])
                count_pair(pairs[f"mode {m}: novel2 vs home"], table[m,0,0,2], table[m,0,0,0])
            if (all(table[1,0,0,f] for f in range(3)) and
                sum(not table[1,0,4,f] for f in range(3)) >= 2 and len(candidates) < 16):
                candidates.append(dict(seed=group[0]["seed"], rows=[r for r in group if r["mode"] == 1]))
    return dict(founders=n, arms=dict(metrics), paired=dict(pairs), replay_candidates=candidates)


def maturation(wave_dir, wave):
    pairs = defaultdict(Counter)
    roots = [wave_dir/s/"run" for s in STAGES[:3]]
    for triple in zip(*(groups(r, wave, s) for r,s in zip(roots, STAGES[:3]))):
        if len({g[0]["seed"] for g in triple}) != 1:
            raise ValueError("unmatched maturation founder")
        t = [{arm(r, "A14"): bool(r["active"]) for r in g} for g in triple]
        for key in t[0]:
            count_pair(pairs[f"{key}: 28800 vs 14400"], t[1][key], t[0][key])
            count_pair(pairs[f"{key}: 57600 vs 28800"], t[2][key], t[1][key])
            count_pair(pairs[f"{key}: 57600 vs 14400"], t[2][key], t[0][key])
    if not pairs or any(sum(v.values()) != N for v in pairs.values()):
        raise ValueError("incomplete matched maturation")
    return pairs


def stage_inventory(root):
    """Only registered paths, in scheduling order. Reject gaps and orphan evidence."""
    folders = {}
    for parent in root.glob("wave-*"):
        suffix = parent.name[5:]
        if (parent.is_symlink() or not parent.is_dir() or not suffix.isascii() or not suffix.isdecimal()
                or len(suffix) != 3 or int(suffix) >= ROUNDS):
            raise ValueError(f"unregistered wave: {parent.name}")
        wave = int(suffix)
        for folder in parent.iterdir():
            if folder.name.startswith(".pending-"):
                continue
            if folder.is_symlink():
                raise ValueError("unexpected link inside wave")
            if folder.name == "maturation.json" and folder.is_file():
                continue
            if folder.name not in STAGES or not folder.is_dir():
                raise ValueError(f"unregistered stage: {folder.name}")
            child = folder/"run"
            inputs = child/"inputs"
            if child.is_symlink() or inputs.is_symlink():
                raise ValueError("unexpected link in worker path")
            if not inputs.is_dir():
                if (folder/"report.json").exists() or (child/"chunks").exists():
                    raise ValueError(f"orphan stage evidence: {folder}")
                continue  # interrupted before the first child inputs were committed
            folders[wave, folder.name] = folder
    pending = set(folders)
    sequence = []
    for wave in range(ROUNDS):
        for stage in order(wave):
            if not pending:
                return sequence
            if (wave, stage) not in pending:
                raise ValueError(f"missing prior stage: wave {wave} {stage}")
            pending.remove((wave, stage))
            sequence.append((wave, stage, folders[wave, stage]))
    return sequence


def summarize(root, *, audit=False):
    """An offline audit rebuilds both reductions from workers without writing files."""
    complete, partial = [], []
    totals = {s: defaultdict(Counter) for s in STAGES}
    pairs = {s: defaultdict(Counter) for s in STAGES}
    physical = logical = results = 0
    done = defaultdict(set)
    inventory = stage_inventory(root)
    for wave, s, folder in inventory:
        path = folder/"report.json"
        if audit:
            expected = plan_bytes(wave, s)
            if ((folder/"plan.txt").read_bytes() != expected or
                    (folder/"run/inputs/plan.txt").read_bytes() != expected):
                raise ValueError("child input differs from registered plan")
            r = stage_result(folder, wave, s)
        elif path.exists():
            r = read(path)
        else:
            continue
        if (r["wave"], r["stage"]) != (wave, s):
            raise ValueError("stage report attached to incorrect assignment")
        v = r["verification"]
        results += v["completed"]
        physical += v["physical_world_ticks"]
        logical += v["logical_world_ticks"]
        if v["completed"] == N*WIDTH[s] and r["analysis"]["founders"] == N:
            done[wave].add(s)
            complete.append(str(path.relative_to(root)))
            for key, c in r["analysis"]["arms"].items():
                totals[s][key].update(c)
            for key, c in r["analysis"]["paired"].items():
                pairs[s][key].update(c)
        else:
            if folder != inventory[-1][2]:
                raise ValueError("incomplete stage followed by additional work")
            partial.append(str(path.relative_to(root)))
    maturation_pairs = defaultdict(Counter)
    for wave, stages in sorted(done.items()):
        if not set(STAGES[:3]).issubset(stages):
            continue
        p = root/f"wave-{wave:03d}"
        cached = p/"maturation.json"
        if audit:
            comparison = maturation(p, wave)
        else:
            anchors = [campaign.digest((p/s/"report.json").read_bytes()) for s in STAGES[:3]]
            if cached.exists():
                detail = read(cached)
                if detail["reports"] != anchors:
                    raise ValueError("maturation reports changed")
                comparison = detail["paired"]
            else:
                comparison = maturation(p, wave)
                save(cached, dict(reports=anchors, paired=comparison))
        for key, counts in comparison.items():
            maturation_pairs[key].update(counts)
    result = dict(complete_stages=complete, partial_stages=partial,
                  complete_waves=sum(len(v)==len(STAGES) for v in done.values()),
                  committed_rows=results, physical_ticks=physical, logical_ticks=logical,
                  arms=totals, paired=pairs, maturation=maturation_pairs)
    if (root/"summary.json").exists():
        previous = read(root/"summary.json")
        if (previous["committed_rows"] > results or
                not set(previous["complete_stages"]).issubset(complete)):
            raise ValueError("previously reported evidence missing from verified inventory")
    if campaign.read_status(root).get("committed_rows", 0) > results:
        raise ValueError("fewer verified rows than recorded by scheduler")
    if not audit:
        save(root/"summary.json", result, replace=True)
    return result


def stage_result(folder, wave, stage):
    child = folder/"run"
    v = verify(child)
    a = analyze(child, wave, stage)
    if a["founders"] != v["completed"]//WIDTH[stage] or v["total"] != N*WIDTH[stage]:
        raise ValueError("incorrect matched coverage")
    return dict(wave=wave, stage=stage, verification=v, analysis=a)


def report_stage(folder, wave, stage):
    result = stage_result(folder, wave, stage)
    save(folder/"report.json", result, replace=True)
    return result["verification"]["completed"] == result["verification"]["total"]


def audit_design(manifest):
    _set_assignment()
    if manifest.exists() and read(manifest)["design"].get("schema") == 2:
        try:
            _set_assignment(read(manifest)["design"]["amendment"])
            if read(manifest)["design"] != json.loads(campaign.encode(freeze())):
                raise ValueError("changed amended design")
        except Exception:
            _set_assignment()
            raise
        return
    expected = json.loads(campaign.encode(freeze()))
    # Prior schedules have the same registered assignment and production
    # fingerprint. Audit only; execution still requires the exact source pin.
    originals = [dict(expected, design=h) for h in (
        "97b18811f89d338bc16f75615c7d201a0ab2c3a6c31188e69fbde9293ac70d7e",
        "83c38a53e62f22671184c6a64873c8c73cb9057bb933eb4a8a19896de67a32e9",
        "7881dea84872fae410fc30e7282ef66d326d3bb0b3d0283be7406829c728d8b1",
        "8e91cc7ec464e39d025ed9d277940d713feadd910d07d2aece977d2b1d0f4dc6",
    )]
    if not manifest.exists() or read(manifest)["design"] not in [expected, *originals]:
        raise ValueError("missing or changed source/design")


def run_child(root, args, deadline, logfile, lock):
    with logfile.open("ab") as log:
        with subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True, pass_fds=(lock.fileno(),)) as proc:
            while proc.poll() is None:
                if time.time() >= deadline or (root/"STOP").exists():
                    child = Path(args[args.index("--root")+1])
                    if (child/"inputs").exists():
                        (child/"STOP").touch()
                time.sleep(2)
            if proc.returncode:
                raise RuntimeError(f"GPU child exit {proc.returncode}; see {logfile}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--hours", type=float, default=12)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("status", "stop", "audit", "resume", "plan-only"):
        mode.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if root == build.ROOT or build.ROOT in root.parents:
        parser.error("keep all run data outside the repository")
    if not 0 < args.hours <= 12 or args.device < 0:
        parser.error("hours must be in (0,12], device nonnegative")
    if args.status:
        print(json.dumps(read(root/"status.json"), indent=2))
        return
    if args.stop:
        if not (root/".lock").exists():
            parser.error("no existing campaign")
        (root/"STOP").touch()
        return
    if args.audit:
        with (root/".lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            audit_design(root/"manifest.json")
            print(json.dumps(summarize(root, audit=True), indent=2))
        return
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.plan_only:
            if any(p.name != ".lock" for p in root.iterdir()):
                raise ValueError("plan-only requires an empty directory")
            reserve_check()
            for stage in STAGES:
                ensure_plan(root/(stage+".txt"), 0, stage)
                backend.read_plan(root/(stage+".txt"))
            save(root/"design.json", freeze())
            return
        manifest = root/"manifest.json"
        if args.resume and not manifest.exists():
            raise ValueError("no run to resume")
        if manifest.exists() and not args.resume:
            raise ValueError("existing run: use --resume")
        if shutil.disk_usage(root).free < 20*1024**3:
            raise ValueError("need at least 20 GiB free before launch")
        gpu = backend._select(args.device)
        if gpu["compute_cap"] != "7.5":
            raise ValueError("requires promoted sm_75 vector4 route")
        reserve_check()
        cfg = json.loads(campaign.encode(dict(design=freeze(), device=args.device,
                     uuid=gpu["uuid"], hours=args.hours)))
        if manifest.exists():
            old = read(manifest)
            if any(old[k] != v for k,v in cfg.items()):
                raise ValueError("frozen campaign configuration changed")
        else:
            if any(p.name != ".lock" for p in root.iterdir()):
                raise ValueError("new run requires an empty root")
            old = dict(cfg, started=None, deadline=None, commit=campaign.commit_id())
            save(manifest, old)
        if args.resume:
            (root/"STOP").unlink(missing_ok=True)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: (root/"STOP").touch())
        rehearsal = root/"rehearsal"
        if old["started"] is None:
            save(root/"status.json", dict(state="rehearsing"), replace=True)
            try:
                with (root/"rehearsal.log").open("ab") as log:
                    subprocess.run([sys.executable, "-BS", str(HERE.parent/"production.py"),
                                    "rehearse", "--root", str(rehearsal), "--device", str(args.device)],
                                   stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=(lock.fileno(),))
            except Exception as exc:
                save(root/"status.json", dict(state="failed", stage="rehearsal", error=str(exc)), replace=True)
                raise
            old.update(started=time.time(), deadline=time.time()+3600*args.hours)
            save(manifest, old, replace=True)
        deadline = old["deadline"]
        try:
            for wave in range(ROUNDS):
                for stage in order(wave):
                    if time.time() >= deadline or (root/"STOP").exists():
                        return
                    if json.loads(campaign.encode(freeze())) != old["design"]:
                        raise ValueError("source changed")
                    if backend._select(args.device)["uuid"] != old["uuid"]:
                        raise ValueError("GPU binding changed")
                    folder = root/f"wave-{wave:03d}"/stage
                    folder.mkdir(parents=True, exist_ok=True)
                    plan, child = folder/"plan.txt", folder/"run"
                    ensure_plan(plan, wave, stage)
                    if (child/"inputs").exists():
                        if (child/"inputs/plan.txt").read_bytes() != plan.read_bytes():
                            raise ValueError("saved plan differs")
                        if report_stage(folder, wave, stage):
                            continue
                    if time.time() >= deadline or (root/"STOP").exists():
                        return
                    save(root/"status.json", dict(state="running", wave=wave, stage=stage,
                         deadline=deadline, child=str(child)), replace=True)
                    width = 8192//WIDTH[stage]*WIDTH[stage]
                    run_child(root, command(child, "--plan", plan, "--device", args.device,
                                            "--max-width", width), deadline, folder/"worker.log", lock)
                    if not report_stage(folder, wave, stage):
                        if not ((root/"STOP").exists() or time.time() >= deadline):
                            raise RuntimeError("unexpected partial child")
                        return
                    summarize(root)
        finally:
            error = sys.exc_info()[1]
            if error is not None:
                save(root/"status.json", dict(state="failed", deadline=deadline, error=str(error)), replace=True)
            else:
                try:
                    result = summarize(root)
                except Exception as exc:
                    save(root/"status.json", dict(state="failed", deadline=deadline, error=str(exc)), replace=True)
                    raise
                save(root/"status.json", dict(state="stopped" if (root/"STOP").exists() else
                     "budget-ended" if time.time() >= deadline else "exited",
                     deadline=deadline, complete_waves=result["complete_waves"],
                     committed_rows=result["committed_rows"]), replace=True)


if __name__ == "__main__":
    main()
