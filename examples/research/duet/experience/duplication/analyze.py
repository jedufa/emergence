"""Recompute the prespecified tests from the paired simulation records."""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.duplication import run as r
from examples.research.duet.experience.upkeep.analyze import require
from examples.research.duet.experience.opening.gradual.audit import encode

DATA = HERE/"data"
DIGEST = re.compile("[0-9a-f]{64}")
NUMBERS = r.HEADER[:-len(r.LABELS)]


def read(path):
    with path.open(newline="") as src:
        rows = csv.DictReader(src)
        require(rows.fieldnames==r.HEADER,"header")
        for raw in rows:
            require(None not in raw and all(raw.values()),"missing or surplus field")
            require(all(raw[k].isdigit() for k in NUMBERS),"unsigned counts")
            require(all(DIGEST.fullmatch(raw[k+"_sha256"]) for k in r.LABELS),"digest format")
            yield {k:int(v) if k in NUMBERS else v for k,v in raw.items()}


def same(b,arm):
    return [b[arm+"_"+k] for k in (*r.MEASURES[:-1],"sha256")]


def audit(b):
    require(b["mode"] in range(3),"mode")
    n = b["active"]
    require(n<=512 and
            max(n,b["at2400"],b["at4800"])<=512,"population")
    for start,label in [(2400,"at2400"),(4800,"at4800"),(57600,"active")]:
        require((b["ticks"]>=start or not b[label]) and (b[label] or b["ticks"]<=start),"clock")
    require(1<=b["ticks"]<=57600 and b["paid"]<=b["decisions"]<=512*b["ticks"] and
            b["ticks"]<=b["decisions"] and b["births"]<=b["decisions"],"development")
    require(b["carriers"]<=n and 3*b["deep"]<=b["width"]<=6*n and b["deep"]<=n and
            b["changes"]<=b["probes"]<=b["decisions"],"census")
    require(b["populated"]<=b["eligible"]<=b["growths"]<=2*b["births"] and
            b["populated"]<=b["placed"]<=6*b["populated"],"opportunity")
    require(b["carriers"]<=b["marks"]<=42*b["carriers"],"marker count")
    require(not b["checks"] or b["mode"]==1 and b["eligible"],"twin check")
    require(not b["placed"] or b["mode"]!=0,"blank writing")
    require(bool(b["placed"])==bool(b["first_mark"]) and
            bool(b["inherited"])==bool(b["first_inherited"]),"first step")
    require(not any(b[k] for k in ("marks","lost","inherited","first_open")) or b["placed"],
            "untraceable entry")
    require(not b["first_open"] or b["first_inherited"] and
            b["first_open"]>=b["first_inherited"],"instant readout")
    require(not b["first_inherited"] or b["first_inherited"]>b["first_mark"],"parent timing")
    require(max(b[k] for k in ("first_mark","first_open","first_inherited"))<=b["ticks"],"time")
    for arm in r.FORK:
        active,ticks,decisions,births,paid,altered = [b[arm+"_"+k] for k in r.MEASURES]
        require(bool(ticks)==bool(n) and ticks<=14400 and (not active or ticks==14400) and
                active<=min(512,n+births),"challenge clock")
        require(ticks<=decisions<=ticks*512 and max(paid,altered,births)<=decisions and
                (arm=="third" or not altered),"challenge accounting")
        if not n:
            require(b["entry_sha256"]==b[arm+"_sha256"],"dead population changed")
    if not b["marks"]:
        require(same(b,"remove")==same(b,"normal"),"unmarked withdrawal")
    if not b["third_altered"]:
        require(same(b,"third")==same(b,"normal"),"unchanged scoring")


def check(rows,seeds):
    require([(b["seed"],b["mode"]) for b in rows]==[(s,m) for s in seeds for m in range(3)],
            "paired order, missing or duplicate")
    for b in rows:
        try:
            audit(b)
        except ValueError as exc:
            raise ValueError(f"{b['seed']}/{b['mode']} {exc}") from exc
    for blank,copy,random in zip(*(rows[m::3] for m in range(3)),strict=True):
        require(copy["first_mark"]==
                random["first_mark"],"unmatched first wiring")
        if not copy["placed"]:
            for a in (copy,random):
                require(all(a[k]==blank[k] for k in r.HEADER if k not in ("mode","checks")),
                        "no writing but different history")
        for a in (copy,random):
            if a["first_mark"]>512 or not a["first_mark"]:
                require(a["prefix_sha256"]==blank["prefix_sha256"],"prefix before first write")


def score(b,key):
    if key=="depth":
        return Fraction(b["deep"],b["active"] or 1)
    if key=="response" and not b["active"]:
        return Fraction(0)
    if key in ("response","partial"):
        return Fraction(b["changes"],b["probes"] or 1)
    return int(b[key+"_active"]>0)


def compare(xs):
    up,down = sum(x>0 for x in xs),sum(x<0 for x in xs)
    n = up+down
    p = min(Fraction(1),Fraction(2*sum(comb(n,k) for k in range(min(up,down)+1)),2**n))
    adj = min(1,p*8)
    return [up,down,len(xs)-n,sum(map(float,xs))/len(xs),float(p),float(adj),
            int(up>down and adj<Fraction(1,20))]


def tests(rows):
    for m in (0,2):
        for metric in ("depth","response","normal"):
            ds = [score(a,metric)-score(b,metric)
                  for a,b in zip(rows[1::3],rows[m::3],strict=True)]
            yield ["copy",r.ARMS[m],metric,*compare(ds)]
    for name in ("third","remove"):
        yield ["copy","copy_"+name,"normal",*compare(
            [score(a,"normal")-score(a,name) for a in rows[1::3]])]


def summarize(rows):
    for m,name in enumerate(r.ARMS):
        group = rows[m::3]
        yield [name,len(group),
               *(sum(b[k]>0 for b in group) for k in
                 ("at2400","at4800","active","placed","inherited","first_open","marks","deep",
                  "changes","normal_active","third_active","remove_active")),
               *(sum(b[k] for b in group) for k in TOTAL),
               *(sum(float(score(b,k)) for b in group)/len(group) for k in ("depth","response"))]


TOTAL = ("ticks decisions births paid growths eligible populated placed inherited lost checks "
         "carriers marks probes changes normal_births third_births remove_births").split()
SUMMARY = ("arm starts at2400 at4800 entrants written transmitted open marked deep response "
           "normal third remove").split()+TOTAL+["mean_depth","mean_response"]
TESTS = "first second metric wins losses ties mean_difference p adjusted passed".split()


def partial(rows):
    for m in (0,2):
        pairs = list(zip(rows[1::3],rows[m::3],strict=True))
        xs = [score(a,"partial")-score(b,"partial") for a,b in pairs]
        yield ["copy",r.ARMS[m],"partial",*compare(xs)]


def render(rows):
    return {"partial.csv":encode(TESTS,partial(rows)),
            "summary.csv":encode(SUMMARY,summarize(rows)),"tests.csv":encode(TESTS,tests(rows)),
            "survivors.csv":encode(["seed","arm","carriers","marks","third_altered",*r.FORK],(
                [b["seed"],r.ARMS[b["mode"]],b["carriers"],b["marks"],b["third_altered"],
                 *(b[name+"_active"] for name in r.FORK)]
                for b in rows if any(b[name+"_active"] for name in r.FORK)))}


def record(raw,out):
    rows = [b for path in raw for b in read(path)]
    check(rows,r.SEEDS)
    out.mkdir()
    (out/"panel.csv").write_bytes(encode(r.HEADER,(b.values() for b in rows)))
    for name,blob in render(rows).items():
        (out/name).write_bytes(blob)
    records = {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    (out/"records.json").write_text(json.dumps(records,indent=2,sort_keys=True)+"\n")
    verify(out)


def verify(folder):
    expected = json.loads((folder/"records.json").read_text())
    require(set(expected)=={"panel.csv","survivors.csv","tests.csv","summary.csv","partial.csv"},"file list")
    for name,digest in expected.items():
        require(sha256((folder/name).read_bytes()).hexdigest()==digest,"changed "+name)
    rows = list(read(folder/"panel.csv"))
    check(rows,r.SEEDS)
    for name,blob in render(rows).items():
        require((folder/name).read_bytes()==blob,"analysis "+name)
    print("Verified",len(rows),"histories and 8 paired tests")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--record",type=Path,nargs="+",help="ordered raw parts, requires a new folder")
    args = cli.parse_args()
    if args.record:
        record(args.record,args.data)
    else:
        verify(args.data)
