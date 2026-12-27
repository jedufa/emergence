"""Prospective test of pre-shock flags in 512 new S2400 histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import time
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import run as r, follow, long_analysis
from examples.research.duet.experience.origin_link import cohort, validation as valid, motors, trace as t
from examples.research.duet.experience.origin_link.trace import require,write
from examples.research.duet.experience.upkeep.analyze import exact

SEEDS=[4080000017+16127*i for i in range(512)]
CONTROL=SEEDS[::64]


def recursive(g,n):
    # Walk active links backwards from each output. Do not reuse the forward
    # impulse algorithm or the classifier in motors.labels.
    kinds=set()
    for i in range(n):
        k=t.sign(g["motor",i,0]-g["motor",i,5])
        if not k:
            continue
        coefficients=[0]*6
        work=[(i,0,k)]
        while work:
            u,age,multiplier=work.pop()
            coefficients[age]+=t.sign(g["input",u])*multiplier
            for j in range(u):
                edge=t.sign(g["edge",u,j])
                if edge:
                    work.append((j,age+1,edge*multiplier))
        if coefficients==[0,-1,1,0,0,0]:
            kinds.add(0)
        if coefficients==[1,-2,1,0,0,0]:
            kinds.add(1)
        if coefficients==[-1,0,1,0,0,0]:
            kinds.add(2)
    return kinds


def prediction(frame,ref):
    counts=[0]*3
    total=0
    if ref["active"]:
        # Recheck hidden values, structural depth and recorded width.
        cohort.survey(frame,ref)
        for pair,state,age,readings in t.snapshot(frame).values():
            g=t.express([t.Material(w,dict(zip(t.layout(w),v,strict=True)),{}) for w,v in pair])
            hits=recursive(g,len(state))
            require(hits==motors.labels(g)-{3},"impulse classification disagreement")
            total+=bool(hits)
            for k in hits:
                counts[k]+=1
    else:
        require(frame is None,"unexpected frame")
    living=ref["active"]
    return dict(prior=counts[0],curvature=counts[1],two_step=counts[2],carriers=total,
                prevalence=Fraction(total,living) if living else None,
                pattern_flag=int(living>0 and 3*total>=living))


def launch(root,jobs):
    root.mkdir(parents=True)
    (root/"snapshots").mkdir()
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build(Path(work),source=r.HERE/"long.cpp",customize=valid.snapshot)
        def task(seed):
            with tempfile.TemporaryDirectory() as folder:
                dest=Path(folder)
                rows,_=follow.one(exe,(seed,valid.ARM),dest)
                table=long_analysis.validate(seed,valid.ARM,rows)
                for label,slot in valid.LABELS.items():
                    if table[slot]["active"]:
                        raw=(dest/("prefix.raw."+label)).read_bytes()
                        path=root/"snapshots"/f"{seed}.{label}.z"
                        path.write_bytes(zlib.compress(raw))
                return rows
        with (root/"panel.csv").open("x",newline="") as out:
            dst=csv.writer(out,lineterminator="\n")
            dst.writerow(follow.HEADER)
            for i,rows in enumerate(pool.map(task,SEEDS),1):
                dst.writerows(rows)
                out.flush()
                if not i%8:
                    print(f"{i}/{len(SEEDS)} in {time.monotonic()-start:.1f}s",flush=True)
    follow.run(root/"control.csv",[(s,valid.ARM) for s in CONTROL],min(2,jobs))


def rankings(rows,feature):
    positive=[r[feature] for r in rows if r["alive72000"]]
    negative=[r[feature] for r in rows if r["alive57600"] and not r["alive72000"]]
    values=[(x>y)-(x<y) for x in positive for y in negative]
    return dict(feature=feature,pairs=len(values),wins=values.count(1),losses=values.count(-1),
                ties=values.count(0),accuracy=Fraction(sum(values)+len(values),2*len(values)) if values else None)


def analyze(root,out):
    records=[]
    controls=[follow.HEADER]
    expected=set()
    with (root/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==follow.HEADER,"unexpected forecast header")
        for s in SEEDS:
            rows=[next(reader,[]) for _ in follow.SPEC]
            if s in CONTROL:
                controls.extend(rows)
            table=long_analysis.validate(s,valid.ARM,rows)
            v=long_analysis.summary(s,valid.ARM,rows[0][0],table)
            for label,slot in valid.LABELS.items():
                ref=table[slot]
                raw=None
                if ref["active"]:
                    name=f"{s}.{label}.z"
                    expected.add(name)
                    raw=zlib.decompress((root/"snapshots"/name).read_bytes())
                values=prediction(raw,ref)
                v.update({("" if label=="source" else "end_")+k:x for k,x in values.items()})
            v["response_flag"]=v["flag"]
            records.append(v)
        require(next(reader,None) is None,"trailing records")
    require({p.name for p in (root/"snapshots").iterdir()}==expected,"incorrect source files")
    with (root/"control.csv").open(newline="") as src:
        require(list(csv.reader(src))==controls,"unmodified simulation mismatch")
    tests=[]
    for other in ("short","third"):
        q=exact([int(v["alive72000"]>0)-int(v[other]>0) for v in records])
        q["adjusted"]=min(1,4*q["p"])
        both=sum(bool(v["alive72000"] and v[other]) for v in records)
        tests.append(dict(restriction=other,both=both,neither=q["ties"]-both,**q))
    out.mkdir(parents=True)
    write(out/"origins.csv",records)
    write(out/"prediction.csv",[valid.table(records,k) for k in ("pattern_flag","response_flag")])
    write(out/"tests.csv",tests)
    write(out/"ranks.csv",[rankings(records,k) for k in ("prevalence","response")])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=3)
    args=cli.parse_args()
    launch(args.out,args.jobs)
    analyze(args.out,args.out/"res")
