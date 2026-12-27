"""Check and reduce the fresh headroom panel using the Python standard library."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.headroom import run
from examples.research.duet.experience.upkeep.analyze import exact, ratio, write

require = run.require
TRACE = (["uid", "age", "width", "depth", "base"] +
         [k for lag in range(1,13) for k in (f"sign{lag}",f"other{lag}")])


def read(path, cases=run.CASES, solo=False):
    data = {}
    with path.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader, None)==run.HEADER, "column names")
        for key in cases:
            rows = [next(reader, []) for _ in run.schedule(key[1], solo)]
            require(key not in data, "duplicate case")
            data[key] = run.validate(key, rows, solo)
        require(next(reader, None) is None, "extra measurements")
    return data


def source(t):
    old = t["source", 24]
    live = old["active"]

    def add(k, start=1):
        return sum(t["source", i][k] for i in range(start, 25))

    probes = add("probes",22)
    signs = add("favors",22)-add("avoids",22)
    data = dict(present=live, width=ratio(old["power"], live),
                silent=ratio(old["silent_power"], 2*live),
                depth=ratio(old["deep"], live), deep_n=old["deep"],
                wide=old["wide"], oldest=old["oldest"], largest=old["largest"],
                any_depth=int(any(t["source",i]["deep"] for i in range(1,25))),
                probes=probes, favors=add("favors",22), avoids=add("avoids",22),
                different=add("different",22), response=ratio(signs,probes))
    for k in ("births","ticks","decisions","proposals","applied","point_changes","additions",
              "deletions","up_attempts","down_attempts","linked","moved"):
        data[k] = add(k)
    for name in ("hard", *run.FORKS):
        valid = (name, 4) in t
        data[name] = int(t[name,4]["active"]>0) if valid else None
        data[name+"_ticks"] = sum(t[name,i]["ticks"] for i in range(1,5)) if valid else None
    return data


def contrasts(values):
    comparisons = [("move", arm, "hard", "hard") for arm in ("blank","link","six")]
    comparisons += [("move","blank",k,k) for k in ("depth","response")]
    comparisons += [("move","move","hard",k) for k in ("repeat","zero","target")]
    comparisons += [("move","move",k,"target") for k in ("recent","older")]
    for left, right, x, y in comparisons:
        paired = [(values[s,left][x], values[s,right][y]) for s in run.SEEDS]
        counts = exact([p-q for p,q in paired])
        counts["adjusted"] = min(1,len(comparisons)*counts["p"])
        yield dict(arm=left, first=x, other=right, second=y,
                   mean_first=mean(p for p,q in paired), mean_second=mean(q for p,q in paired),
                   **counts)


def compare(values):
    for arm in run.ARMS:
        subset = [values[s,arm] for s in run.SEEDS]
        row = dict(arm=arm, origins=len(subset),
                   living=sum(r["present"]>0 for r in subset),
                   with_depth=sum(r["deep_n"]>0 for r in subset),
                   with_probes=sum(r["probes"]>0 for r in subset),
                   positive=sum(r["response"]>0 for r in subset),
                   negative=sum(r["response"]<0 for r in subset))
        for k in subset[0]:
            if k in ("width","silent","depth","response") or k.endswith("_ticks"):
                row[k] = mean(r[k] for r in subset) if subset[0][k] is not None else None
            elif k in ("largest","oldest"):
                row[k] = max(r[k] for r in subset)
            else:
                row[k] = sum(r[k] for r in subset) if subset[0][k] is not None else None
        yield row


def selected(values):
    return next((s for s in run.SEEDS if values[s,"move"]["hard"]), run.SEEDS[0]), "move"


def choices(path, t):
    """Check all agents in the solo pre-shock census, then compare identical lag cohorts."""
    last_id = 256 + source(t)["births"]
    with path.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader, None)==TRACE, "trace columns")
        agents = {}
        for record in reader:
            require(len(record)==len(TRACE), "trace length")
            r = dict(zip(TRACE, map(int, record), strict=True))
            uid = r["uid"]
            require(uid not in agents and 1 <= uid <= last_id and
                    0 <= r["age"] <= 57600 and 0 <= r["base"] < 7 and
                    0 <= r["depth"] <= r["width"] <= 12, "invalid agent trace")
            agents[uid] = r
            for lag in range(1,13):
                sign, act = r[f"sign{lag}"], r[f"other{lag}"]
                if r["age"]<12:
                    require((sign,act)==(0,-1), "short history")
                else:
                    require(sign in (-1,1) and 0 <= act < 7 and
                            (lag<=r["depth"] or act==r["base"]), "lag cannot reach motor")
    final = t["source",24]
    require(len(agents)==final["active"] and
            sum(r["width"] for r in agents.values())==final["power"] and
            sum(r["width"]>=7 for r in agents.values())==final["wide"] and
            sum(r["depth"]>=7 for r in agents.values())==final["deep"], "trace census")
    eligible = [r for r in agents.values() if r["age"]>=12]
    for lag in range(1,13):
        changes = favorable = contrary = 0
        for r in eligible:
            b, other = r["base"], r[f"other{lag}"]
            good, bad = (b, other) if r[f"sign{lag}"]==1 else (other,b)
            changes += good!=bad
            favorable += good==5 and bad!=5
            contrary += bad==5 and good!=5
        yield dict(lag=lag, eligible=len(eligible), different=changes, favors=favorable,
                   avoids=contrary, response=ratio(favorable-contrary,len(eligible)))


def analyze(panel, out, solo=None):
    data = read(panel)
    values = {k:source(t) for k,t in data.items()}
    key = selected(values)
    out.mkdir(parents=True)
    write(out/"origins.csv", (dict(seed=s,arm=a,**values[s,a]) for s,a in run.CASES))
    write(out/"effects.csv", contrasts(values))
    write(out/"summary.csv", compare(values))
    if solo is not None:
        replay = read(solo/"panel.csv", [key], True)[key]
        require(replay=={k:v for k,v in data[key].items() if k[0] in ("source","hard")},
                "solo replay differs from panel")
        write(out/"ages.csv", choices(solo/"choices.csv", replay))
    return key


def manifest(path):
    return {f.name:sha256(f.read_bytes()).hexdigest() for f in path.iterdir() if f.is_file()}


def verify_primary(root):
    require(manifest(root/"solo")==manifest(root/"alternative"), "alternate build differs")
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)/"recomputed"
        key = analyze(root/"panel.csv",out,root/"solo")
        require(manifest(out)==manifest(root/"res"), "changed headroom tables")
    from examples.research.duet.experience.headroom import lineage
    lineage.verify(root)
    return key


def verify(root):
    from examples.research.duet.experience.headroom import blank, frozen, register, replay
    key = verify_primary(root)
    register.verify(root)
    blank.verify(root)
    frozen.verify(root)
    replay.verify(root, False)
    replay.verify(root, True)
    return key


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    g = cli.add_mutually_exclusive_group()
    g.add_argument("--out", type=Path)
    g.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.check:
        result = verify(args.root)
    else:
        directory = args.root/"solo"
        result = analyze(args.root/"panel.csv", args.out or args.root/"res",
                         directory if directory.exists() else None)
    print("Selected", run.SEEDS.index(result[0]), *result)
