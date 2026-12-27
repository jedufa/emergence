"""Descriptive motor contrasts on the saved forecast challenge-entry populations."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.filters import analyze as a, fields
from examples.research.duet.experience.origin_link.trace import require, sign


def contrasts(g,units,history,step):
    """Two symmetric changes about the recorded second reading B, in units of 96."""
    b=history[1]

    def score(d,r):
        readings=(b+r,b,b+d,*history[3:])
        h=a.t.reconstruct(g,len(units),readings)
        votes=sum(u.gain*sign(x) for u,x in zip(units,h,strict=True))
        check=a.unroll(g,len(units),readings)
        require(tuple(u.actual for u in check)==h and sum(u.score for u in check)==96*votes,
                "disagreement on synthetic score")
        return votes

    return score(step,0)-score(-step,0),score(0,step)-score(0,-step)


def diagnose(raw,row,rank,step):
    agents=a.census(raw,57600,int(row["alive57600"]))
    people=[]
    counts=Counter()
    for pair,h,age,history in agents.values():
        g=a.t.express([a.t.Material(n,dict(zip(a.t.layout(n),v,strict=True)),{}) for n,v in pair])
        units=a.unroll(g,len(h),history)
        require(tuple(u.actual for u in units)==h,"hidden state")
        _,weights,_=a.describe(units)
        hits=[v for v in a.TARGETS if v in weights]
        counts.update(hits)
        if hits:
            people.append((g,units,history,weights))
    require(len(people)==int(row["carriers"]) and
            [counts[v] for v in a.TARGETS]==[int(row[k]) for k in ("prior","curvature","two_step")],
            "different carrier counts")
    require(people,"empty carrier set")
    focal=max(a.TARGETS,key=lambda v:counts[v])
    c=Counter()
    for g,units,history,w in people:
        if not w[focal]:
            continue
        c["units"]+=sum(u.gain!=0 and u.oriented==focal for u in units)
        c["weight"]+=w[focal]
        c["opposite"]+=w[a.reverse(focal)]
        c["rise"]+=w[a.RISE]>0
        c["fall"]+=w[a.reverse(a.RISE)]>0
        c["both"]+=w[a.RISE]>0 and w[a.reverse(a.RISE)]>0
        if len(history)<3 or not 1+step<=history[1]<=1023-step:
            continue
        c["eligible"]+=1
        old,recent=contrasts(g,units,history,step)
        for label,x in (("old",old),("recent",recent)):
            c[label+"_sum"]+=x
            c[label+"_pos"]+=x>0
            c[label+"_zero"]+=x==0
            c[label+"_neg"]+=x<0
        c["old_stronger"]+=abs(old)>abs(recent)
        c["equal"]+=abs(old)==abs(recent)
        c["recent_stronger"]+=abs(old)<abs(recent)
    cols=("units weight opposite rise fall both eligible old_sum old_pos old_zero old_neg "
          "recent_sum recent_pos recent_zero recent_neg old_stronger equal recent_stronger").split()
    require(sum(c[k] for k in ("old_stronger","equal","recent_stronger"))==c["eligible"]
            and c["eligible"]<=counts[focal]<=c["units"],"probe accounting")
    name=next(k for k,v in a.PATTERNS.items() if v==focal)
    return dict(rank=rank,seed=int(row["seed"]),pattern=name,agents=counts[focal],
                **{k:c[k] for k in cols})


def run(root,step=4):
    require(1<=step<=511,"invalid increment")
    folder=root/"origin_link/forecast"
    with (folder/"res/origins.csv").open(newline="") as src:
        records=list(csv.DictReader(src))
    require([int(r["seed"]) for r in records]==fields.forecast.SEEDS,"forecast index")
    for rank,row in enumerate(fields.select(records),1):
        raw=zlib.decompress((folder/"snapshots"/(row["seed"]+".source.z")).read_bytes())
        yield diagnose(raw,row,rank,step)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="archive directory containing origin_link")
    cli.add_argument("--step",type=int,default=4)
    args=cli.parse_args()
    rows=list(run(args.root,args.step))
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
