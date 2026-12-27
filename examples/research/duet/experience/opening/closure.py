"""Compare permanent eligibility with closing at 2,400 on the same local origins."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import follow as f, local, long_analysis as obs
from examples.research.duet.experience.upkeep import analyze as a

ARMS = ("K4","P2400")


def histories(path,seeds,study):
    names = local.ARMS if study is local else ("P2400",)
    with path.open(newline="") as src:
        reader = csv.reader(src)
        a.require(next(reader,None)==study.HEADER,"history header")
        for seed in seeds:
            for name in names:
                rows = [next(reader,[]) for _ in f.SPEC]
                arm,level = study.config(name)
                for row,(phase,i) in zip(rows,f.SPEC):
                    a.require(len(row)==len(study.HEADER)
                              and row[study.HEADER.index("seed"):study.HEADER.index("start")]==
                              [str(seed),arm,phase,str(i)]
                              and row[study.HEADER.index("first_grand")-1]==str(level),"unexpected panel order")
                if name in ARMS:
                    t = obs.validate(seed,name,rows,study=study)
                    list(obs.restrictions(seed,name,t))
                    yield seed,name,rows[0][0],t
        a.require(next(reader,None) is None,"trailing history")


def matched(left,right):
    a.require(left[1]==ARMS[0] and right[1]==ARMS[1] and left[0]==right[0],"mismatched arms")
    a.require(left[2]==right[2],"different 512-step prefix")
    a1,b1 = left[3],right[3]
    checks = f.SPEC if not a1["source",1]["active"] else [("source",1)]
    for key in checks:
        x,y = a1[key],b1[key]
        a.require(all(x[k]==v for k,v in y.items() if k!="duration"),"mismatched common observations")


def report(seed,name,prefix,t):
    opening = t["source",1]
    mild = t["source",24]
    end = t["hard",4]
    def total(k):
        return sum(t["source",i][k] for i in range(2,25))
    def challenge(k):
        return sum(t["hard",i][k] for i in range(1,5))

    births = total("births")
    deaths = opening["active"]+births-mild["active"]
    a.require(deaths>=0 and births==total("resting")+total("mixed")+total("gathering")
              and (name=="K4" or births==total("resting")),"post-closure accounting")
    return dict(seed=seed,name=name,prefix=prefix,opening_births=opening["births"],
                alive2400=opening["active"],alive4800=t["source",2]["active"],
                alive57600=mild["active"],alive72000=end["active"],
                births=births,deaths=deaths,rate=a.ratio(births,total("decisions")),
                density=a.ratio(total("decisions"),total("ticks")),
                **{k:total(k) for k in ("resting","mixed","gathering","breeders","related","ticks",
                                         "decisions","paid","exposure","third_paths")},
                depth=mild["deep"],width=a.ratio(mild["power"],mild["active"]),
                cap=mild["at_cap"],empty=mild["zero_width"],any57600=mild["any"],
                challenge_ticks=challenge("ticks"),challenge_decisions=challenge("decisions"),
                challenge_births=challenge("births"),challenge_deep=end["deep"],
                short=t["short",4]["active"],third=t["third",4]["active"])


def read(root,seeds=local.SEEDS):
    cases = {}
    permanent = histories(root/"local/panel.csv",seeds,local)
    timed = histories(root/"closure/panel.csv",seeds,f)
    for left,right in zip(permanent,timed,strict=True):
        matched(left,right)
        for record in (left,right):
            cases[record[:2]]=report(*record)
    return cases


def totals(cases):
    for name in ARMS:
        group = [v for (k,a1),v in cases.items() if a1==name]
        observed = [v for v in group if v["alive2400"]]
        def count(k):
            return sum(v[k]>0 for v in group)
        def total(k):
            return sum(v[k] for v in group)
        def average(k):
            return mean(v[k] for v in observed) if observed else None
        yield dict(name=name,n=len(group),entered=len(observed),
                   **{k:count(k) for k in ("alive4800","alive57600","alive72000","depth","short","third")},
                   population2400=total("alive2400"),population57600=total("alive57600"),
                   with_birth=count("births"),with_rest_pair=count("resting"),
                   mean_rate=average("rate"),mean_density=average("density"),
                   **{k:total(k) for k in ("births","deaths","resting","mixed","gathering","breeders",
                                         "ticks","decisions","paid","exposure",
                                         "challenge_ticks","challenge_decisions","challenge_births")})


def effects(cases,seeds=local.SEEDS):
    for metric in ("births","rate"):
        values = [[cases[seed,name][metric] for seed in seeds] for name in ARMS]
        result = a.exact([i-j for i,j in zip(*values)])
        result["adjusted"]=min(1,5*result["p"])
        yield dict(first="K4",second="P2400",endpoint=metric,**result)
    for metric in ("alive57600","alive72000","depth"):
        differences = [int(cases[s,"P2400"][metric]>0)-int(cases[s,"K4"][metric]>0) for s in seeds]
        result = a.exact(differences)
        result["adjusted"]=min(1,5*result["p"])
        yield dict(first="P2400",second="K4",endpoint=metric,**result)


def analyze(root,out):
    cases = read(root)
    out.mkdir(parents=True)
    a.write(out/"origins.csv",cases.values())
    a.write(out/"totals.csv",totals(cases))
    a.write(out/"effects.csv",effects(cases))


def verify(root):
    root = Path(root)
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)/"tables"
        analyze(root,out)
        for file in out.iterdir():
            a.require(file.read_bytes()==(root/"closure/res"/file.name).read_bytes(),"changed "+file.name)
    print("Verified 96 matched histories, exact common records at the switch and five comparisons.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="directory containing local/panel.csv")
    cli.add_argument("--jobs",type=int,default=2)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--analyze",action="store_true")
    group.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    if args.jobs<1:
        cli.error("jobs must be positive")
    if args.verify:
        verify(args.root)
    elif args.analyze:
        analyze(args.root,args.root/"closure/res")
    else:
        directory = args.root/"closure"
        directory.mkdir(parents=True,exist_ok=True)
        f.run(directory/"panel.csv",[(s,"P2400") for s in local.SEEDS],args.jobs)
