"""Portable matched Duet studies. These commands do not execute simulations."""
import contextlib
import csv
import hashlib
import io
from itertools import islice
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DUET = ROOT / "examples/research/duet"
DUP = DUET / "experience/duplication"
UINT = 2**32 - 1
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,62}")
MISSION_BANDS = (2538, 2638, 2738)  # million-key mission and rehearsal namespaces
SURVEY = range(2251000001, 2251000001+15013*100000, 15013)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def load(path):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(isinstance(data, dict), "expected JSON object")
    return data


def integer(v, key, low=0, high=UINT):
    require(type(v) is int and low <= v <= high, f"invalid {key}, expected {low}..{high}")
    return v


def design(spec):
    """One matched field per founder, with a predeclared family of survival contrasts."""
    required = {"name", "backend", "first", "stride", "founders", "arms", "contrasts"}
    allowed = required | {"field_first", "prefix", "ticks"}
    require(required <= spec.keys(), f"missing keys {sorted(required - spec.keys())}")
    require(spec.keys() <= allowed, f"unknown keys {sorted(spec.keys() - allowed)}")
    require(isinstance(spec["name"], str) and NAME.fullmatch(spec["name"]), "invalid name")
    require(spec["backend"] in ("cpu", "cuda"), "backend must be cpu or cuda")
    n = integer(spec["founders"], "founders", 1, 32768)
    stride = integer(spec["stride"], "stride", 1)
    first = integer(spec["first"], "first")
    field = integer(spec.get("field_first", first), "field_first")
    integer(max(first, field) + stride*(n-1), "last identifier")
    seeds = range(first, first+n*stride, stride)
    fields = range(field, field+n*stride, stride)
    if "field_first" in spec:
        require(set(seeds).isdisjoint(fields), "novel fields overlap founders")
    integer(spec.get("prefix", 57600), "prefix", 1, 57600)
    integer(spec.get("ticks", 14400), "ticks", 1, 14400)
    arms = {}
    require(isinstance(spec["arms"], list) and 2 <= len(spec["arms"]) <= 32, "need 2..32 arms")
    for item in spec["arms"]:
        if spec["backend"] == "cuda":
            require(isinstance(item, list) and len(item) == 4, "CUDA arm is [label, mode, law, intervention]")
            label, mode, law, action = item
            code = (integer(mode, "mode", 0, 2), integer(law, "law", 0, 4), integer(action, "action", 0, 4))
            require(code not in arms.values(), "repeated CUDA condition")
        else:
            label, code = item, ()
        require(isinstance(label, str) and NAME.fullmatch(label) and label not in arms, "invalid or duplicate arm")
        arms[label] = code
    contrasts = spec["contrasts"]
    require(isinstance(contrasts, list) and 1 <= len(contrasts) <= 32, "need 1..32 contrasts")
    seen = set()
    for pair in contrasts:
        require(isinstance(pair, list) and len(pair) == 2 and
                all(isinstance(k, str) and k in arms for k in pair), "contrast must specify two named arms")
        require(pair[0] != pair[1] and frozenset(pair) not in seen, "self or repeated contrast")
        seen.add(frozenset(pair))
    return seeds, fields, arms


def artifacts(spec):
    seeds, fields, arms = design(spec)
    prefix, ticks = spec.get("prefix", 57600), spec.get("ticks", 14400)
    plan, assignments = io.StringIO(), io.StringIO()
    assignments.write("seed,arm,field,prefix,ticks\n")
    for s, f in zip(seeds, fields):
        for label, code in arms.items():
            assignments.write(f"{s},{label},{f},{prefix},{ticks}\n")
            if code:
                print(s, *code, f, prefix, ticks, file=plan)
    files = {"assignments.csv": assignments.getvalue().encode(), "spec.json": encode(spec)}
    if spec["backend"] == "cuda":
        files["plan.txt"] = plan.getvalue().encode()
    files["manifest.json"] = encode(dict(schema="duet.matched.v1", endpoint="active>0",
        method="paired exact sign, two-sided, Bonferroni", files={k: digest(v) for k,v in files.items()}))
    return files


def verify(folder, spec):
    files = artifacts(spec)
    for name, blob in files.items():
        path = folder / name
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == blob, f"missing or changed {path}")
    if "plan.txt" in files:
        from examples.research.duet.experience.cuda import backend
        backend.read_plan(folder / "plan.txt")
    return digest(files["manifest.json"])


def _fixed_gpu_keys(previous):
    """Reconstruct the signed-copy calibration and full tiers, including unused reserves.

    Follow cuda/five_hour_plan.py before the live CSV collision check. That
    launcher also requires a released source manifest. Verify the sorted
    inventory against delay/matched/PROTOCOL.md, independent of tier chosen.
    """
    allocated = set()
    counter = 0
    while len(allocated) < (512+32768+16384)*5:
        draw = f"duet-five-hour-v1/duet-copied-signs-20261228/{counter}".encode()
        counter += 1
        key = int.from_bytes(hashlib.sha256(draw).digest()[:4], "big")
        if key not in previous and key not in SURVEY and key//1000000 not in MISSION_BANDS:
            allocated.add(key)
    receipt = hashlib.sha256()
    for key in sorted(allocated):
        receipt.update(f"{key}\n".encode())
    require(receipt.hexdigest() == "1aa399d7f6fa4c2ab67a8e4d2108615ec63000a4a8aa134d39da03a445e50ce1",
            "fixed GPU reservation drift")
    return allocated


def check_public(keys):
    """Check indexed tables and fixed schedules. Supply private or dynamic keys separately."""
    from examples.research.duet.experience import verify_inheritance_studies as inventory
    from examples.research.duet.experience.cuda import mission
    fixed = [design(load(DUP / name)) for name in
             ("delay/matched/spec.json", "delay/matched/signal/spec.json")]
    ranges = [
        # Overnight A/B/C founders, alternate fields and opt-in replacement banks.
        *(range(first, first + 4096*256 + 65536) for first in range(1900000000, 1960000000, 10000000)),
        # Autopilot prospect survey, prospect panel and mechanism fields.
        SURVEY,
        range(2480000309, 2480000309+104729*8000, 104729),
        range(2710000027, 2710000027+99041*2000, 99041),
        # Reversals allocates eight fields per complete uint32 block.
        # Birth hunt and inquiry each allow 1,000 four-field blocks.
        range(3260000047, UINT+1, 79031),
        *(range(first, first+65537*4000, 65537) for first in (3400000247, 3700000001)),
        # CPU delay/PROTOCOL.md, ENERGY.md and matched/spec.json, even before results.
        *(range(first, first+11801*108, 11801) for first in (1647100013, 1657100033)),
        *(range(first, first+11801*96, 11801) for first in (1667100077, 1677100099)),
        *(keys for founders, fields, _ in fixed for keys in (founders,fields)),
    ]
    for key in sorted(keys):
        require(key//1000000 not in MISSION_BANDS and not any(key in band for band in ranges),
                f"scheduled identifier {key}")
    with contextlib.redirect_stdout(io.StringIO()):
        used = inventory.assignments()
        used.update(int(row.split()[i]) for row in mission.historical() for i in (0, 4))
        # Only these two seed lists preceded the frozen five-hour allocation.
        for name in ("relative", "outcomes"):
            used.update(map(int, (DUP/name/"seeds.txt").read_text().split()))
        conflicts = _fixed_gpu_keys(used).intersection(keys)
        if conflicts:
            raise ValueError(f"scheduled identifier {min(conflicts)} in fixed GPU allocation")
        used.update((2870000039, 2870104800))
        for path in DUET.rglob("seeds.txt"):
            used.update(int(x) for x in path.read_text().split() if x.isdecimal())
        inventory.check_proposal(sorted(keys), used, folder=DUET)


def experiment(args):
    import fcntl
    spec = load(args.spec)
    seeds, fields, arms = design(spec)
    keys = set(seeds) | set(fields)
    registry = args.registry.resolve()
    target = registry / spec["name"]
    if not args.verify:
        registry.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(registry.is_dir(), "missing registry")
    with (registry / ".lock").open("rb" if args.verify else "ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if args.verify else fcntl.LOCK_EX)
        for folder in sorted(registry.iterdir()):
            if folder.name == ".lock" or folder.name.startswith(".pending-"):
                continue
            require(folder.is_dir() and not folder.is_symlink(), "use a dedicated registry directory")
            if folder == target:
                require(args.verify, "already reserved, use --verify")
                continue
            prior = load(folder / "spec.json")
            require(prior.get("name") == folder.name, "registry name mismatch")
            verify(folder, prior)
            a, b, _ = design(prior)
            require(keys.isdisjoint(a) and keys.isdisjoint(b), f"reserved by {folder.name}")
        if args.reserved:
            reserved = args.reserved.read_text().split()
            require(reserved and all(x.isascii() and x.isdigit() and int(x) <= UINT for x in reserved),
                    "bad or empty reserved inventory")
            require(keys.isdisjoint(map(int, reserved)), "external reservation collision")
        if args.verify:
            # Publication may have added this study to the CSV inventory in the meantime.
            sha = verify(target, spec)
        else:
            check_public(keys)
            with tempfile.TemporaryDirectory(dir=registry, prefix=".pending-") as tmp:
                stage = Path(tmp)
                for name, blob in artifacts(spec).items():
                    (stage / name).write_bytes(blob)
                sha = verify(stage, spec)
                stage.rename(target)
    return dict(name=spec["name"], backend=spec["backend"], founders=len(seeds), assignments=len(seeds)*len(arms),
                plan=str(target), manifest_sha256=sha, status="verified" if args.verify else "reserved",
                public_inventory="at reservation only" if args.verify else "checked fixed Duet schedules and indexed tables",
                private_inventory="supplied list only" if args.reserved else "unknown",
                maximum_logical_ticks=len(seeds)*len(arms)*(spec.get("prefix",57600)+spec.get("ticks",14400)))


def published(label, full):
    """Call the historical verifier before selecting one recorded contrast."""
    from examples.research.duet.experience.duplication import panel_audit
    with contextlib.redirect_stdout(io.StringIO()) as checks:
        panel_audit.run(False)
    table = DUP / "paired.csv"
    row = next((r for r in panel_audit.read(table) if r["study"]+"/"+r["comparison"] == label), None)
    require(row is not None, "unknown study/contrast, see experience/duplication/paired.csv")
    out = {k: (v if k in ("study", "comparison") else int(v) if k in ("assigned","wins","losses","ties")
               else float(v) if v else None) for k,v in row.items()}
    out.update(verification="five-panel audit passed", source=str(table.relative_to(ROOT)), sha256=digest(table.read_bytes()))
    if full:
        out["audit"] = checks.getvalue().splitlines()
    if row["comparison"].endswith("_response"):
        out["endpoint"] = "fraction of changed probes"
        return out
    # Some controls come from an earlier matched panel or a withdrawal branch.
    study = row["study"]
    left, right = row["comparison"].removesuffix("_survival").split("_vs_")
    right_study, endpoint = study, "normal"
    if (study, right) in {("feedback","energy"), ("recurrence","copy")}:
        right_study, right = "relative", "copy"
    elif study == "readings" and right in ("energy", "balance"):
        right_study = "outcomes"
    elif right.startswith(("intake_", "repeat_")) or study == "recurrence":
        right, endpoint = left, right.split("_")[-1]
    paths = []
    def extract(panel, arm, measure):
        path = DUP / panel / "data/panel.csv"
        paths.append(str(path.relative_to(ROOT)))
        return {int(r["seed"]): int(r[measure+"_active"]) > 0
                for r in panel_audit.read(path) if r["arm"] == arm}
    a, b = extract(study, left, "normal"), extract(right_study, right, endpoint)
    require(a.keys() == b.keys() and len(a) == out["assigned"], "panel coverage drift")
    wins, losses = [k for k in a if a[k] > b[k]], [k for k in a if a[k] < b[k]]
    require((len(wins),len(losses)) == (out["wins"],out["losses"]), "panel comparison drift")
    out.update(endpoint="survival at 72000", left_survived=sum(a.values()), right_survived=sum(b.values()))
    if full:
        out.update(panels=paths, winning_seeds=wins, losing_seeds=losses)
    return out


def contrast(left, right, family, full):
    wins = sorted(s for s in left if left[s] > right[s])
    losses = sorted(s for s in left if left[s] < right[s])
    w, l = len(wins), len(losses)
    n = w+l
    result = dict(assigned=len(left), wins=w, losses=l, ties=len(left)-n,
                  difference_pp=round(100*(w-l)/len(left), 6))
    if full:
        result.update(winning_seeds=wins, losing_seeds=losses)
    if family is None:
        return result
    # Sum the short tail in integers so very small p values stay nonzero.
    term = total = 1
    for i in range(1, min(w,l)+1):
        term = term*(n+1-i)//i
        total += term
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 12
        raw = min(Decimal(1), Decimal(2*total)/Decimal(1 << n))
        result.update(p=str(raw), adjusted=str(min(Decimal(1), raw*family)))
    return result


def result_lines(stream, plan, gpu, sha):
    """Hash the consumed bytes and bound CUDA validation to its normal batch width."""
    if gpu:
        from examples.research.duet.experience.cuda import backend
        cases = backend.read_plan(plan / "plan.txt")
        header = stream.readline()
        require(header == backend.HEADER, "invalid GPU schema")
        sha.update(header)
        yield header.decode("ascii")
        for start in range(0, len(cases), backend.MAX_WIDTH):
            chunk = cases[start:start+backend.MAX_WIDTH]
            records = list(islice(stream, len(chunk)))
            backend.validate(chunk, header + b"".join(records))
            for line in records:
                sha.update(line)
                yield line.decode("ascii")
        require(not stream.read(1), "unexpected extra GPU rows")
    else:
        for line in stream:
            sha.update(line)
            yield line.decode("utf-8")


def survey(folder, output, full):
    """Use the original offline verifier before pairing both arms and restoring early deaths."""
    folder = folder.resolve()
    plan = load(folder / "plan.json")
    first = integer(plan["first"], "first", 0, 99999)
    n = integer(plan["n"], "n", 1, 10000)
    require(first+n <= 100000 and plan["arms"] == [0,8], "unsupported prospect survey")
    table = folder / "origins.csv"
    data = table.read_bytes()
    audit = subprocess.run([sys.executable, "-BS", "-m", "prospect.survey", str(folder),
                            "--first", str(first), "--n", str(n), "--audit"],
                           cwd=DUET/"autopilot", capture_output=True, text=True)
    require(audit.returncode == 0, "prospect audit failed, check prepare.py staging and raw evidence: "
            + audit.stderr.strip().split("\n")[-1][:200])
    require(table.read_bytes() == data and plan == load(folder/"plan.json"), "survey changed during audit")
    a, b = {}, {}
    pairs = io.StringIO()
    pairs.write("seed,arm,entry_active,active\n")
    early = 0
    for i, row in enumerate(csv.DictReader(io.StringIO(data.decode()))):
        seed = int(row["seed"])
        require(seed == 2251000001 + 15013*(first+i), "unexpected survey order")
        entry = integer(int(row["living"]), "living", 0, 512)
        early += not entry
        for key, arm, states in (("end","intact",a), ("restricted","restricted",b)):
            require(bool(row[key]) == bool(entry), "missing or unexpected survey branch")
            active = integer(int(row[key] or 0), key, 0, 512)
            states[seed] = active > 0
            pairs.write(f"{seed},{arm},{entry},{active}\n")
    require(len(a) == n, "missing survey starts")
    # This protocol registered no significance claim. Preserve descriptive counts only.
    result = contrast(a, b, None, full)
    if output:
        with output.open("xb") as dest:
            dest.write(pairs.getvalue().encode())
    return dict(result, verification="prospect audit passed", endpoint="survival at 72000",
                left="intact", right="restricted", early_losses=early,
                left_survived=sum(a.values()), right_survived=sum(b.values()),
                results_sha256=digest(data), scope="descriptive, all survey starts")


def analyze(args):
    if args.survey:
        require(not args.results, "survey takes no separate results file")
        return survey(args.survey, args.write_pairs, args.full)
    require(not args.write_pairs, "--write-pairs requires --survey")
    if args.published is not None:
        require(not args.results, "published analysis takes no results file")
        return published(args.published, args.full)
    require(args.results, "--results required for --plan")
    spec = load(args.plan / "spec.json")
    sha = verify(args.plan, spec)
    seeds, fields, arms = design(spec)
    field_map = dict(zip(seeds, fields))
    observed = {label:{} for label in arms}
    entries = dict.fromkeys(arms, 0)
    sha_results = hashlib.sha256()
    gpu = spec["backend"] == "cuda"
    labels = {code:name for name,code in arms.items()}
    forks = {}
    with args.results.open("rb") as stream:
        lines = result_lines(stream, args.plan, gpu, sha_results)
        src = csv.DictReader(lines)
        header = src.fieldnames or []
        required = {"seed","active"} if gpu else {"seed","active","arm"}
        require(len(set(header)) == len(header) and required.issubset(header), "missing or duplicate columns")
        for row in src:
            require(None not in row and None not in row.values(), "ragged result")
            s = int(row["seed"])
            require(s in seeds, "extra founder")
            if gpu:
                label = labels[tuple(int(row[k]) for k in ("mode","law","intervention"))]
                fork = tuple(row[k] for k in ("entry_hash","entry_active","dev_ticks"))
                require(forks.setdefault((s,row["mode"]),fork) == fork, "inconsistent fork")
            else:
                label = row["arm"]
                checks = (("field", field_map[s]), ("prefix",spec.get("prefix",57600)), ("ticks",spec.get("ticks",14400)))
                for key, expected in checks:
                    require(key not in row or int(row[key]) == expected, "mismatched "+key)
            require(label in arms and s not in observed[label], "duplicate or unknown arm")
            alive = integer(int(row["active"]), "active", 0, 512) > 0
            if "entry_active" in row:
                entered = integer(int(row["entry_active"]), "entry_active", 0, 512) > 0
                require(entered or not alive, "survival after early extinction")
                entries[label] += entered
            observed[label][s] = alive
    require(all(len(v) == len(seeds) for v in observed.values()), "missing assigned founder or arm")
    contrasts = [dict(left=l, right=r, **contrast(observed[l], observed[r],len(spec["contrasts"]),args.full))
                 for l,r in spec["contrasts"]]
    return dict(manifest_sha256=sha, results_sha256=sha_results.hexdigest(), founders=len(seeds), contrasts=contrasts,
                survived={k:sum(v.values()) for k,v in observed.items()},
                early_losses={k:len(seeds)-n for k,n in entries.items()} if "entry_active" in header else None,
                scope="Complete assignment check, no verification of simulator identity or independent replication")


def register(subparsers):
    plan = subparsers.add_parser("experiment", help="reserve or verify a matched Duet CPU/CUDA design without executing it")
    plan.add_argument("spec", type=Path)
    plan.add_argument("--registry", type=Path, required=True, help="dedicated shared local directory")
    plan.add_argument("--reserved", type=Path,
                      help="whitespace-separated keys for private plans, dynamic campaigns and unindexed history")
    plan.add_argument("--verify", action="store_true", help="recompute an existing plan and verify all files")
    plan.set_defaults(handler=experiment)
    analysis = subparsers.add_parser("analyze", help="audit a Duet publication or analyze a frozen all-founder experiment")
    mode = analysis.add_mutually_exclusive_group(required=True)
    mode.add_argument("--published", metavar="STUDY/CONTRAST")
    mode.add_argument("--survey", type=Path, help="prospect.survey directory with staged autopilot sources")
    analysis.add_argument("--write-pairs", type=Path, help="export audited survey pairs to a new CSV")
    mode.add_argument("--plan", type=Path, help="frozen experiment directory")
    analysis.add_argument("--results", type=Path, help="complete CPU assignment CSV with active, or ordered CUDA output")
    analysis.set_defaults(handler=analyze)
