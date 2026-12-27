"""Audit all four previously surviving native founder rows through every extension."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.native_return import run as r
from examples.research.duet.experience.upkeep import analyze as a


def digest(directory):
    return {f:sha256((directory/f).read_bytes()).hexdigest() for f in ("path.csv","copies.csv","ledger.csv")}


def check(directory):
    a.require(digest(directory)==json.loads((HERE/"expected.json").read_text()),"primary replay changed")
    ledger = r.read(directory/"ledger.csv")
    a.require(len(ledger)==86 and ledger[:30]==r.read(HERE.parent/"bias/ledger.csv"),"archived ledger")


def summary(root):
    prefixes = {}
    for key in r.KEYS:
        seed,route,price = key
        d = root/"runs"/r.name(key)
        path,copies = r.read(d/"path.csv"), r.read(d/"copies.csv")
        a.require(path[0]==r.HEADER and copies[0]==r.FORK,"column names")
        rows = r.validate(key,path[1:],copies[1:],root/"previous.csv")
        a.require(prefixes.setdefault(seed,path[1:29])==path[1:29],"different prefixes")
        if key==r.KEYS[0]:
            check(d)
            tape = r.read(d/"ledger.csv")
            events = 0
            for line,v in zip(tape[2:],rows,strict=True):
                events += int(line[2])
                a.require(int(line[0])==v["start"]+v["ticks"] and events==2*v["born"]+256-v["active"],
                          "event accounting")
        for period in range(3):
            block = rows[period*28:period*28+28]
            at,last = block[23],block[-1]
            n = sum(x["probes"] for x in block[-2:])
            score = a.ratio(sum(x["favors"]-x["avoids"] for x in block[-2:]),n)
            short,target = (copies[2*period-1:2*period+1] if period else (None,None))
            success = int(last["active"]>0 and score*10>1 and not (int(short[3]) or int(target[3]))) if period else None
            yield dict(seed=seed,route=route,denom=price,period=period+1,lag=last["lag"],
                       start_shock=at["active"],deep_before=at["third"],deep_after=last["third"],
                       active=last["active"],completed=last["start"]+last["ticks"],births=last["born"],
                       period_fees=sum(x["paid"] for x in block),probes=n,response=score,
                       short=int(short[3]) if period else None,target=int(target[3]) if period else None,
                       passed=success)


def analyze(root,out):
    records = list(summary(root))
    out.mkdir(parents=True)
    a.write(out/"periods.csv",records)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    analyze(args.root,args.out)
