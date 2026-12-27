"""Prospective repeat, one history and two causal comparisons per origin."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from math import comb
from pathlib import Path
import sys
import tempfile
import time
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import run as r, follow, long_analysis
from examples.research.duet.experience.origin_link import cohort
from examples.research.duet.experience.origin_link.trace import require,write
from examples.research.duet.experience.upkeep.analyze import exact

SEEDS=[4270000017+7907*i for i in range(256)]
CONTROL=SEEDS[::32]
ARM="S2400"
LABELS={"source":("source",24),"end":("hard",4)}


def snapshot(cu,level,opening,alt):
    path=opening/"long.cpp"
    src=path.read_text()
    for before,label in [('    w.pool=false;', "source"),
                         ('    if (solo && (std::fclose(out)',"end")]:
        inserted="""    if (!solo) {
        auto* frame=std::fopen((std::string(argv[1])+".LABEL").c_str(),"wbx");
        assert(frame);
        boundary(*z,frame,frame);
        if (std::fclose(frame)) return 5;
    }
""".replace("LABEL",label)
        src=r.replace(path,src,before,inserted+before)
    path.write_text(src)


def launch(root,jobs):
    root.mkdir(parents=True)
    (root/"snapshots").mkdir()
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        tmp=Path(work)
        exe=r.build(tmp,source=r.HERE/"long.cpp",customize=snapshot)
        def task(seed):
            with tempfile.TemporaryDirectory() as folder:
                dest=Path(folder)
                rows,_=follow.one(exe,(seed,ARM),dest)
                t=long_analysis.validate(seed,ARM,rows)
                for label,slot in LABELS.items():
                    raw=(dest/("prefix.raw."+label)).read_bytes()
                    cohort.survey(raw,t[slot])
                    path=root/"snapshots"/f"{seed}.{label}.z"
                    path.write_bytes(zlib.compress(raw))
                return rows
        with (root/"panel.csv").open("x",newline="") as out:
            dst=csv.writer(out,lineterminator="\n")
            dst.writerow(follow.HEADER)
            for i,rows in enumerate(pool.map(task,SEEDS),1):
                dst.writerows(rows)
                out.flush()
                if not i%4:
                    print(f"{i}/{len(SEEDS)} in {time.monotonic()-start:.1f}s",flush=True)
    follow.run(root/"control.csv",[(s,ARM) for s in CONTROL],min(2,jobs))


def fisher(hit,miss,false,correct):
    # Upper tail for hits among all survivors, conditional on both margins.
    require(min(hit,miss,false,correct)>=0,"negative count")
    yes=hit+false
    no=miss+correct
    winners=hit+miss
    return sum(comb(yes,k)*comb(no,winners-k)
               for k in range(hit,min(yes,winners)+1))/comb(yes+no,winners)


def table(rows,name):
    live=[r for r in rows if r["alive57600"]]
    cells={(v,w):sum(bool(r[name])==v and bool(r["alive72000"])==w for r in live)
           for v in (False,True) for w in (False,True)}
    totals=dict(hit=cells[True,True],miss=cells[False,True],false=cells[True,False],
                correct=cells[False,False])
    p=fisher(**totals) if name!="flag" else None
    return dict(feature=name,entrants=len(live),**totals,p=p,
                adjusted=min(1,4*p) if p is not None else None)


def analyze(root,out):
    records=[]
    controls=[follow.HEADER]
    patterns=[]
    require({p.name for p in (root/"snapshots").iterdir()}==
            {f"{s}.{label}.z" for s in SEEDS for label in LABELS},"incorrect source files")
    with (root/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==follow.HEADER,"unexpected validation header")
        for s in SEEDS:
            rows=[next(reader,[]) for _ in follow.SPEC]
            if s in CONTROL:
                controls.extend(rows)
            t=long_analysis.validate(s,ARM,rows)
            v=long_analysis.summary(s,ARM,rows[0][0],t)
            for label,slot in LABELS.items():
                raw=zlib.decompress((root/"snapshots"/f"{s}.{label}.z").read_bytes())
                fixed,union,counts=cohort.survey(raw,t[slot])
                require(fixed<=union<=t[slot]["deep"],"overcount")
                v[label+"_fixed"]=fixed
                v[label+"_any"]=union
                for (i,j,k,q),n in sorted(counts.items()):
                    patterns.append(dict(seed=s,at=label,i=i,j=j,k=k,orientation=q,count=n,
                                         active=t[slot]["active"]))
            records.append(v)
        require(next(reader,None) is None,"trailing records")
    with (root/"control.csv").open(newline="") as src:
        require(list(csv.reader(src))==controls,"unmodified simulation mismatch")
    tests=[]
    for other in ("short","third"):
        q=exact([int(v["alive72000"]>0)-int(v[other]>0) for v in records])
        q["adjusted"]=min(1,4*q["p"])
        tests.append(dict(restriction=other,**q))
    out.mkdir(parents=True)
    write(out/"origins.csv",records)
    write(out/"prediction.csv",[table(records,k) for k in ("source_fixed","source_any","flag")])
    write(out/"tests.csv",tests)
    with (out/"patterns.csv").open("x",newline="") as dst:
        writer=csv.DictWriter(dst,fieldnames="seed at i j k orientation count active".split(),
                              lineterminator="\n")
        writer.writeheader()
        writer.writerows(patterns)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=2)
    args=cli.parse_args()
    launch(args.out,args.jobs)
    analyze(args.out,args.out/"res")
