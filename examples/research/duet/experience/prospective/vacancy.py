"""Reproduce the one-tick reservation with two byte-checked allocator builds."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
if not __package__:
    sys.path.insert(0, str(REPO))
from examples.research.duet.experience.prospective.study import OUTPUT

BRANCHES = ("intact", "first", "reserve253", "reserve496", "swap")
REASONS = ("98040", "98041", "next", "parents", "reuse253", "reuse496")
FIELDS = {
    "window": ("branch part " + OUTPUT).split(),
    "branch": ("branch end active slot40 slot41 at_turn food waste energy97001 energy97548 "
               "next_action next_intake next_energy later_events").split(),
    "arrival": "branch reason step uid parent_a parent_b slot site".split(),
    "pair": ("left right first_choice_step agent left_action right_action first_event_step "
             "equal_windows equal_states").split(),
    "control": "branch snapshots bytes original_sha256 disposable_sha256".split(),
    "detail": ("branch step agent slot site before action amount end_site end_energy end_health "
               "prior_food prior_waste prior_impact prior_scent unique_step kind uid parent_a parent_b "
               "event_site").split(),
}
# The 13 common rows and 15 per branch from the earlier childless.csv.
PRIOR = "b5ed2acd0bfee7c2aaf1a7096ede5a30b45a5234c5cccfe4c9ca2763823b3d86"
EXPECTED = {
    "arrival": "9e5980cd20609351124becd8ce77522722dc0df4db49de3ccd14bac761d16da2",
    "branch": "38f8cf34165aedc758a807b1e55c31419434f6ce383737935a5813e2128d2718",
    "control": "ddd744bd103f4c9a2aa5be5bab9fe295a7e27810f42ea84821f5607f0d92e200",
    "detail": "dbdca69c40610ce0209754af10c319c2078f928d868fd240d9aef3a6e6f958fc",
    "pair": "440d64a883e4a77dea8cd5a14e22df1a6760d018ff9d0010f531bbccc00cf063",
    "window": "b7d50c5d0d9a875ce036744101ee85d03979431a82c3805931e4cdcefa889f98",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def disposable(tmp):
    native = Path("engine/perf/cuda_full_evolution_v2/native")
    for path in (native, Path("examples/research")):
        shutil.copytree(REPO/path, tmp/path, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    kernel = tmp/native/"full_evolution_v2.cu"
    old = """        int child = -1;
        for (int slot = 0; slot < kCapacity; ++slot) {
            if (!is_alive(alive, slot)) {
                child = slot;"""
    replacement = """        int child = -1;
        for (int slot = 0; slot < kCapacity; ++slot) {
            const int candidate = available_slot(slot, tick);
            if (candidate >= 0 && !is_alive(alive, candidate)) {
                child = candidate;"""
    text = kernel.read_text()
    require(text.count(old) == 1, "unexpected reference birth allocator")
    kernel.write_text(text.replace(old, replacement))
    return tmp/HERE.relative_to(REPO)/"vacancy.cpp"


def execute(tmp, modified, detail=False):
    tmp.mkdir()
    exe = tmp/"world"
    source = disposable(tmp) if modified else HERE/"vacancy.cpp"
    flags = ["-DVACANCY_PATCH"] if modified else []
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    *flags, source, "-o", exe], check=True)
    return subprocess.check_output([exe, "--detail" if detail else tmp])


def run(root):
    if root.exists():
        require(not any(root.iterdir()), "choose an empty destination")
    tables = {k: [] for k in FIELDS}
    with tempfile.TemporaryDirectory() as work:
        original, modified = Path(work)/"original", Path(work)/"modified"
        baseline = execute(original, False)
        old = b"".join(line for line in baseline.splitlines(keepends=True) if line.startswith(b"window,"))
        require(sha256(old).hexdigest() == PRIOR, "original 28-window histories changed")
        print("Matched both earlier histories. Running the disposable build.", file=sys.stderr, flush=True)
        raw = execute(modified, True)
        require(raw.startswith(baseline), "changed controls in temporary build")
        for name in BRANCHES[:2]:
            a, b = [(d/(name+".bin")).read_bytes() for d in (original, modified)]
            require(a == b and len(a) > 0, "unequal control states")
            tables["control"].append([name, 21, len(a), sha256(a).hexdigest(), sha256(b).hexdigest()])
        for tag, *items in csv.reader(raw.decode().splitlines()):
            require(tag in FIELDS and tag != "control" and len(items) == len(FIELDS[tag]), "output shape")
            tables[tag].append(items)
    root.mkdir(parents=True, exist_ok=True)
    for tag, rows in tables.items():
        with (root/(tag+".csv")).open("x", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(FIELDS[tag])
            writer.writerows(rows)


def load(root, tag, keys):
    with (root/(tag+".csv")).open(newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader, None) == FIELDS[tag], "bad header for "+tag)
        data = {}
        for key in keys:
            row = next(reader, [])
            require(len(row) == len(FIELDS[tag]) and row[:len(key)] == list(map(str, key)),
                    "missing or reordered "+tag)
            data[key] = [int(x) if not col.endswith("_sha256") else x
                         for col, x in zip(FIELDS[tag][len(key):], row[len(key):])]
        require(next(reader, None) is None, "trailing "+tag)
        return data


def verify(root: Path):
    """Audit the six tables without a compiler or saved agent state."""
    root = Path(root)
    turn = 32437
    schedules = [("common", j) for j in range(1, 14)] + [
        (name, j) for name in BRANCHES for j in range(14, 29)]
    windows = load(root, "window", schedules)
    original = "".join(",".join(map(str, ("window", *key, *windows[key])))+"\n"
                       for key in schedules[:43])
    require(sha256(original.encode()).hexdigest() == PRIOR, "original counts changed")
    controls = load(root, "control", [(n,) for n in BRANCHES[:2]])
    for n, size, a, b in controls.values():
        require(n == 21 and size >= 265472*n and len(a) == 64 and a == b, "control byte mismatch")
    outcomes = {n: v for (n,), v in load(root, "branch", [(n,) for n in BRANCHES]).items()}
    arrivals = load(root, "arrival", [(n, r) for n in BRANCHES for r in REASONS])
    answers = {}
    for i, name in enumerate(BRANCHES):
        steps = births = 0
        live = 256
        for j in range(1, 29):
            v = dict(zip(OUTPUT.split(), windows[name if j > 13 else "common", j]))
            t, d, b, count = [v[k] for k in ("ticks", "decisions", "births", "active")]
            duration = 2400 if j <= 24 else 3600
            require(min(v.values()) >= 0 and bool(t) == bool(live) and t <= duration
                    and (not count or t == duration) and count <= min(512, live+b)
                    and t <= d <= 512*t and v["breeders"] <= b <= d//2
                    and v["favors"]+v["avoids"]+v["same"] == v["probes"] <= v["checks"] <= d
                    and not v["altered"], "invalid window")
            live = count
            steps += t
            births += b
        end, active, j40, j41, occupied, food, waste, e, f, action, amount, balance, events = outcomes[name]
        extra = i in (1, 4)
        require((steps, live) == (end, active) and (not active or end == 72000)
                and j40 == (253 if i in (1, 3) else 496) and j41 == (-1, 496, -1, -1, 253)[i]
                and occupied == (511 if i in (2, 3) else 512)
                and (food, waste) == ((46, 60) if i else (53, 53)), "turn or endpoint")
        require(e == 68-15*extra and f == outcomes["intact"][8]-15*extra
                and (action, amount) == ((5, 7) if extra else (0, 0))
                and balance in (e+amount-int(action==5), e+amount-int(action==5)-15),
                "parent response")
        require(events == 2*(births+256-98040-extra)+occupied-active, "event accounting")
        for reason in REASONS:
            time, uid, a, b, slot, site = arrivals[name, reason]
            if not time:
                require(reason == "parents" and not any(arrivals[name, reason]), "missing birth")
                continue
            require(turn <= time <= end and 0 < a < b < uid <= births+256
                    and 0 <= slot < 512 and 0 <= site < 1024, "arrival record")
            if reason not in ("98040", "98041"):
                require(time > turn, "not a later birth")
            if reason.startswith("reuse"):
                require(slot == int(reason[5:]), "wrong reuse slot")
            if reason == "parents":
                require((a, b) == (97001, 97548), "wrong parental pair")
        require(arrivals[name, "98040"] == [turn, 98040, 96839, 97676, j40, 208]
                and arrivals[name, "next"][1] == 98041+extra, "unexpected birth order")
        child = arrivals[name, "98041"]
        require(child == ([turn, 98041, 97001, 97548, j41, 697] if extra else arrivals[name, "next"]),
                "unexpected child")
        answers[name] = dict(end=end, active=active)
    require(answers["intact"] == dict(end=72000, active=455)
            and answers["first"] == dict(end=58221, active=0), "baseline endpoint")
    pairs = load(root, "pair", [(a, b) for i, b in enumerate(BRANCHES) for a in BRANCHES[:i]])
    for (a, b), (step, uid, x, y, changed, equal, states) in pairs.items():
        if step:
            require(turn < step <= 32945 and 0 < uid < 98040 and uid != 98034
                    and min(x, y) >= 0 and max(x, y) < 7 and x != y, "choice mismatch")
        else:
            require((uid, x, y) == (0, -1, -1), "choice sentinel")
        require((turn < changed <= max(answers[a]["end"], answers[b]["end"]) if changed
                 else outcomes[a][-1] == outcomes[b][-1])
                and equal == sum(windows[a, j] == windows[b, j] for j in range(14, 29))
                and 0 <= states <= 15, "post-release comparison")
    detail = load(root, "detail", [("intact",), ("reserve253",)])
    left, right = detail.values()
    require(left[:5] == right[:5]
            and left[:2]+[left[5], right[5]] == pairs["intact", "reserve253"][:4]
            and left[14:17] == right[14:17] and left[17:] != right[17:], "detail trace")
    hashes = {k: sha256((root/(k+".csv")).read_bytes()).hexdigest() for k in FIELDS}
    require(hashes == EXPECTED, "evidence digest differs")
    restored = all(answers[k]["active"] for k in ("reserve253", "reserve496"))
    lost = not any(answers[k]["active"] for k in ("first", "swap"))
    return dict(seed=3670150464, carrier=98034, step=turn, outcomes=answers, sha256=hashes,
                both_reservations_rescue_and_both_extra_births_fail=restored and lost)


def recheck_detail(root):
    with tempfile.TemporaryDirectory() as work:
        raw = execute(Path(work)/"short", True, detail=True)
    lines = [r[1:] for r in csv.reader(raw.decode().splitlines()) if r[0] == "detail"]
    with (root/"detail.csv").open(newline="") as src:
        require(list(csv.reader(src)) == [FIELDS["detail"], *lines], "short replay differs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="audit existing tables only")
    mode.add_argument("--detail", action="store_true", help="also replay to 32,945 to check detail.csv")
    args = cli.parse_args()
    if args.detail:
        recheck_detail(args.folder)
    elif not args.check:
        run(args.folder)
    print(json.dumps(verify(args.folder), indent=2))
