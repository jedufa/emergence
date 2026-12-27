"""Compare responses to earlier gains while holding the final transition fixed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.native_return import survivor as s
from examples.research.duet.experience.upkeep import analyze as a


def records(d,route):
    tests=s.check(route,d)
    raw=s.r.read(d/"context.raw")
    windows=s.r.read(d/"path.csv")
    a.require(len(raw)==24,"incomplete context table")
    for p in (1,2,3):
        tick=72000*p
        late=[dict(zip(s.r.HEADER,v,strict=True)) for v in windows[28*p-1:28*p+1]]
        counts={}
        keys=[(-1,k) for k in (0,1)]+[(j,k) for j in (0,1) for k in (5,-7,0)]
        for row,key in zip(raw[(p-1)*8:p*8],keys,strict=True):
            t,parity,change,plus,minus,both,neither=map(int,row)
            n=plus+minus+both+neither
            a.require(t==tick and (parity,change)==key and min(plus,minus,both,neither)>=0 and
                      (parity==-1 or n==48*int(late[-1]["active"])),"contexts")
            counts[key]=(n,plus,minus)
            yield dict(route=route,tick=t,assay="factual" if parity==-1 else "common",parity=parity,
                       change=("flat" if change else "changed") if parity==-1 else str(change),
                       cases=n,plus=plus,minus=minus,both=both,neither=neither,effect=a.ratio(plus-minus,n))
        if route[p-1]=="2":
            for i,k in enumerate(("probes","favors","avoids")):
                a.require(sum(counts[-1,j][i] for j in (0,1))==sum(int(x[k]) for x in late),
                          "does not reconcile to earlier factual comparison")
        for j in (0,1):
            net=sum(counts[j,k][1]-counts[j,k][2] for k in (5,-7))
            earlier=tests[84*p-3+j]["early"]
            a.require(earlier==a.ratio(net,2*counts[j,5][0]),"earlier marginal")


def analyze(root,out):
    data=[v for route in ("121","111") for v in records(root/route,route)]
    a.require(s.r.read(root/"121/context.raw")[:8]==s.r.read(root/"111/context.raw")[:8],"prefix context")
    out.mkdir(parents=True)
    a.write(out/"choices.csv",data)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--simulate",action="store_true")
    args=cli.parse_args()
    if args.simulate:
        with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(2) as pool:
            exe=s.r.build(Path(work))
            list(pool.map(lambda route:s.replay(exe,route,args.root/route,context=True),("121","111")))
    analyze(args.root,args.out)
