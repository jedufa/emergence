"""Reconcile sources, signs and costs with the original 512 intact near worlds."""
import argparse
import csv
from pathlib import Path
if __package__:
    from .run import ARMS, KEYS, a, validate
else:
    from run import ARMS, KEYS, a, validate
from examples.research.duet.experience.random_pair import analyze as prior

NAMES=("full","connected","free","delayed")


def records(panel,reference):
    with panel.open(newline="") as src, reference.open(newline="") as old:
        reader,base=csv.reader(src),csv.reader(old)
        a.require(next(reader,None)==a.HEADER and next(base,None)==prior.HEADER,"header")
        for seed in KEYS:
            ref=prior.validate(seed,"near",[next(base,[]) for _ in prior.stages("near")])
            prior.validate(seed,"split",[next(base,[]) for _ in prior.stages("split")])
            paths={"full":ref}
            for arm in ARMS:
                paths.update(validate(seed,arm,[next(reader,[]) for _ in range(40 if arm=="free" else 32)]))
            for arm in NAMES:
                t=paths[arm]
                if arm!="full":
                    # There is no charge when the expressed width is zero.
                    # Compare all whole windows before any exposure.
                    for i in range(1,25):
                        u=ref["source",i]
                        if u["exposure"]:
                            break
                        a.require(all(u[k]==n for k,n in t["source",i].items()),"pre-exposure mismatch")
                if arm=="connected":
                    a.require(not sum(v["empty_payers"] for v in t.values()),"empty charge")
                end=t["source",24]
                yield dict(seed=seed,arm=arm,first=t["source",1]["active"],deep_n=end["deep"],
                           hard_fee=sum(t["hard",j]["paid"] for j in range(1,5)),**a.summary(t))
        a.require(next(reader,None) is None and next(base,None) is None,"trailing data")


def contrasts(rows):
    for col,name,other in (
        [("present",n,"full") for n in ("connected","free")]+
        [("alive",n,"full") for n in NAMES[1:]]+
        [("alive","free",n) for n in ("delayed","connected")]+
        [("alive",n,"short") for n in NAMES[1:]]):
        x=[int(rows[k,name][col]>0) for k in KEYS]
        y=[(rows[k,name]["short"] if other=="short" else int(rows[k,other][col]>0)) for k in KEYS]
        effect=a.exact([i-j for i,j in zip(x,y)])
        effect["adjusted"]=min(1,10*effect["p"])
        yield dict(metric=col,first=name,second=other,first_count=sum(x),second_count=sum(y),**effect)


def analyze(panel,reference,directory):
    data={(r["seed"],r["arm"]):r for r in records(panel,reference)}
    directory.mkdir(parents=True)
    a.write(directory/"origins.csv",data.values())
    a.write(directory/"effects.csv",contrasts(data))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("original",type=Path)
    cli.add_argument("directory",type=Path)
    args=cli.parse_args()
    analyze(args.panel,args.original,args.directory)
