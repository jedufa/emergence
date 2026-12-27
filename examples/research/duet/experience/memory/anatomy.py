"""Descriptive decomposition of two-unit decisions. Compare against frozen flexible.csv."""
import argparse
import csv
from pathlib import Path
if __package__:
    from . import flexible as f
else:
    import flexible as f

STAGES=[*f.a.TRAIN,"own_start","own"]
READ=["1","2","3","4","5","6","1800","5400"]
FIELDS=("count up down off_up off_down fixed_up fixed_down mismatch broken tick uid unit u v a b c d "
        "prior current amount delta partner loss_action gain_action off fixed age").split()
LABELS=["direct","loop"]
BASE=f.a.explore.OBS+f.a.EXTRA
HEADER=["seed","host","units","model","time",
        *(m+"_"+k for m in LABELS for k in FIELDS),*BASE]


def cases():
    return [k for k in f.cases() if k[-1] in (0,1)]


def validate(key,rows):
    if len(rows)!=8:
        raise ValueError("incomplete replay")
    for i,r in enumerate(rows):
        if len(r)!=len(HEADER) or r[:5]!=list(map(str,(*key,READ[i]))):
            raise ValueError("identity error")
        x=dict(zip(HEADER,map(int,r)))
        if min(x[k] for k in BASE)<0 or x["coded"]!=x["loop_count"]+x["direct_count"]:
            raise ValueError("mismatched paths")
        for name in LABELS:
            y={k:x[name+"_"+k] for k in FIELDS}
            n=y["count"]
            if (min(y[k] for k in FIELDS[:12])<0 or y["mismatch"]>n or y["broken"]>y["up"]
                    or any(y[m+"up"]+y[m+"down"]>n for m in ("","off_","fixed_"))):
                raise ValueError("bad tally")
            if not y["uid"]:
                if any(y[k] for k in FIELDS[9:]):
                    raise ValueError("incomplete example")
                continue
            if (not y["broken"] or y["unit"] not in (0,1) or y["age"]<2 or not 1<abs(y["amount"])<=7
                    or y["prior"]+y["amount"]-1!=y["current"] or y["gain_action"]!=5
                    or y["loss_action"]==5 or y["off"] not in (0,1,3)
                    or y["fixed"] not in range(4) or y["tick"]%19!=7):
                raise ValueError("invalid matched example")
            u,v,a,b,c,d=(y[k] for k in ("u","v","a","b","c","d"))
            offset=0 if x["model"] else 32
            if abs(u)!=1 or y["delta"]!=u*(y["current"]-y["prior"]):
                raise ValueError("wrong signed difference")
            if name=="direct":
                if a or c or d or b*v!=-u or y["partner"]!=v*(y["current"]-offset):
                    raise ValueError("wrong direct partner")
            elif v or a!=-1 or d!=1 or b*c!=-1 or y["partner"]!=c*u*(y["prior"]-offset):
                raise ValueError("wrong loop partner")
    return rows


def check(path,reference):
    old=f.load(reference)
    keys=cases()
    with path.open() as stream:
        r=csv.reader(stream)
        if next(r,None)!=HEADER:
            raise ValueError("wrong header")
        rows=list(r)
    if len(rows)!=8*len(keys):
        raise ValueError("unexpected rows")
    for index,key in enumerate(keys):
        for stage,r in zip(STAGES,validate(key,rows[index*8:index*8+8])):
            x=old[f.MODELS[key[-1]]][stage]
            if any(int(r[HEADER.index(k)])!=x[k][index//2] for k in BASE):
                raise ValueError(f"replay mismatch at {index} {stage}")
    return len(rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--flexible",type=Path,required=True)
    cli.add_argument("--score-only",action="store_true")
    cli.add_argument("--jobs",type=int,default=2)
    args=cli.parse_args()
    if not args.score_only:
        f.a.explore.run(args.output,args.jobs,cases(),
                        Path(__file__).with_suffix(".cpp"),HEADER,validate)
    print("Fully matched records",check(args.output,args.flexible))
