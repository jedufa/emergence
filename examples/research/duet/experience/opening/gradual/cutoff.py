"""Enumerate the planned withdrawal times for the selected local-law origin."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.opening import follow, long_analysis, run
from examples.research.duet.experience.opening.gradual import audit, panel, withdraw
from examples.research.duet.experience.upkeep.run import require

SEED = withdraw.SEED
CASES = [("SR",0), *(("SL",2400+4800*i) for i in range(12)),
         ("SL",57600), ("SL",None), ("SA",2400)]
HEADER = ["history","cutoff", *panel.HEADER]


def customize(cu, level, opening, alternate):
    panel.customize(cu, level, opening, alternate)
    degree = opening/"degree.hpp"
    body = run.replace(degree, degree.read_text(), "unsigned rule, stage;",
                       "unsigned rule, stage, cutoff;")
    place = "    assert(ceiling==check && ceiling<=4);"
    degree.write_text(run.replace(degree, body, place, place+"""
    if (rule==2 && tick>=cutoff) ceiling=0;
    assert(tick<cutoff || !ceiling);"""))
    path = opening/"long.cpp"
    path.write_text(run.replace(path, path.read_text(), ">>arm>>gate::rule)", ">>arm>>gate::rule>>gate::cutoff)"))


def key(name,cutoff):
    return [name, str(cutoff) if cutoff is not None else "open"]


def run_case(exe, case):
    name, cutoff = case
    arm,rule = panel.config(name)
    steps = 72000 if cutoff is None else cutoff
    with tempfile.TemporaryDirectory() as work:
        prefix = Path(work)/"start"
        raw = subprocess.check_output([exe, prefix], input=f"{SEED} {arm} {rule} {steps}\n", text=True)
        digest = sha256(prefix.read_bytes()).hexdigest()
    rows = [[*key(*case),digest,*r] for r in csv.reader(raw.splitlines())]
    require(len(rows)==len(follow.SPEC), "incomplete run")
    return rows


def generate(out, jobs):
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = run.build(Path(work), source=run.HERE/"long.cpp", customize=customize)
        with (out/"panel.csv").open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER)
            for i, rows in enumerate(pool.map(lambda case:run_case(exe,case), CASES), 1):
                writer.writerows(rows)
                stream.flush()
                print(f"{i}/{len(CASES)} complete", flush=True)


def references():
    reader = csv.reader(io.StringIO(audit.join(HERE/"repeat").decode(), newline=""))
    require(next(reader)==panel.HEADER, "repeat header")
    earlier = {code:rows for seed,code,rows in audit.restore(reader, panel.REPEAT)
               if seed==SEED and code in ("SR","SA","SL")}
    data = (HERE/"withdrawal/panel.csv").read_bytes()
    require(withdraw.analyze(data)==(HERE/"withdrawal/episodes.csv").read_bytes(), "withdrawal drift")
    records = csv.reader(io.StringIO(data.decode(), newline=""))
    require(next(records)==withdraw.HEADER, "withdrawal header")
    earlier["withdrawn"] = earlier["SL"][:24]+[r[2:] for r in records if r[:2]==[str(SEED),"1"]]
    return earlier


def analyze(data):
    known = references()
    reader = csv.reader(io.StringIO(data.decode(), newline=""))
    require(next(reader)==HEADER, "timing header")
    for name,c in CASES:
        raw = [next(reader, []) for _ in follow.SPEC]
        require(all(r[:2]==key(name,c) for r in raw), "schedule changed")
        rows = [r[2:] for r in raw]
        if name!="SL" or c is None:
            require(rows==known[name], "reference changed "+name)
        else:
            require(rows[:c//2400]==known["SL"][:c//2400], "prefix changed before cutoff")
            if c==57600:
                require(rows==known["withdrawn"], "withdrawal mismatch")
        t = long_analysis.validate(SEED,name,rows,study=audit)
        list(long_analysis.restrictions(SEED,name,t))
        if c is not None:
            require(all(not (v["admitted"] or v["gather_parents"]) for v in t.values()
                        if v["start"]>=c), "open after closure")
        intact = [v for (p,i),v in t.items() if p in ("source","hard")]
        def total(k, vs=intact):
            return sum(v[k] for v in vs)
        x,y,z,end = [t[k] for k in (("source",1),("source",2),("source",24),("hard",4))]
        yield dict(history=name, cutoff=key(name,c)[1], at2400=x["active"], rest_second=y["resting"],
                   at4800=y["active"], established=int(bool(y["active"] and y["resting"])),
                   entered=z["active"], deep=z["deep"], end=end["active"], deep_end=end["deep"],
                   ticks=total("ticks"), decisions=total("decisions"), paid=total("paid"),
                   births=total("births"), gather_births=total("mixed")+total("gathering"),
                   after_close="" if c is None else total("births",[v for v in intact if v["start"]>=c]),
                   short=t["short",4]["active"], third=t["third",4]["active"],
                   **{p+"_altered":total("altered",[t[p,i] for i in range(1,5)]) for p in ("short","third")})
    require(next(reader, None) is None, "trailing observations")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path, help="rerun from tick zero in a new directory")
    cli.add_argument("--jobs",type=int,default=2,choices=(1,2))
    cli.add_argument("--evidence",type=Path, default=HERE/"timing")
    args = cli.parse_args()
    if args.out:
        generate(args.out,args.jobs)
        (args.out/"episodes.csv").write_bytes(audit.table(list(analyze((args.out/"panel.csv").read_bytes()))))
    else:
        require((args.evidence/"episodes.csv").read_bytes()==audit.table(list(
            analyze((args.evidence/"panel.csv").read_bytes()))), "wrong episodes")
    print("Verified 16 matched schedules, all common developmental windows and four references.")
