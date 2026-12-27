"""Rechallenge the same sixteen populations under common alternative food fields."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import follow, long_analysis, run
from examples.research.duet.experience.origin_link import forecast, validation
from examples.research.duet.experience.origin_link.trace import require, write

FIELDS=tuple(4060000011+10193*i for i in range(8))
PHASES=("hard","third")
EXTRA=[(key,phase,i) for key in FIELDS for phase in PHASES for i in range(1,5)]
HEADER=["field","source_sha256",*follow.HEADER]


def select(records):
    entrants=[]
    for r in records:
        seed,alive,carriers,flag=(int(r[k]) for k in ("seed","alive57600","carriers","pattern_flag"))
        require(0<=carriers<=alive<=512 and flag==int(alive>0 and 3*carriers>=alive),"carrier counts")
        if alive:
            entrants.append((-Fraction(carriers,alive),seed,r))
    require(len(entrants)>=16,"fewer than sixteen entrants")
    return [r for _,seed,r in sorted(entrants,key=lambda item:item[:2])[:16]]


def reference(root):
    original=root.parent.parent/"origin_link/forecast"
    with (original/"res/origins.csv").open(newline="") as src:
        records=list(csv.DictReader(src))
    require([int(r["seed"]) for r in records]==forecast.SEEDS and
            all(r["name"]==validation.ARM for r in records),"forecast index")
    chosen=select(records)
    selected={int(r["seed"]) for r in chosen}
    panels={}
    with (original/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==follow.HEADER,"forecast panel header")
        for seed in forecast.SEEDS:
            rows=[next(reader,[]) for _ in follow.SPEC]
            if seed in selected:
                panels[seed]=rows
        require(next(reader,None) is None,"trailing forecast records")
    cases=[]
    for rank,r in enumerate(chosen,1):
        seed=int(r["seed"])
        rows=panels[seed]
        table=long_analysis.validate(seed,validation.ARM,rows)
        raw=zlib.decompress((original/"snapshots"/f"{seed}.source.z").read_bytes())
        source=table["source",24]
        counts=forecast.prediction(raw,source)
        require(source["active"]==int(r["alive57600"]) and
                counts["carriers"]==int(r["carriers"]) and rows[0][0]==r["prefix"] and
                table["hard",4]["active"]==int(r["alive72000"]) and
                table["third",4]["active"]==int(r["third"]),"forecast summary disagrees")
        flag=int(r["pattern_flag"])
        alive=int(int(r["alive72000"])>0)
        status=(("rejection","miss"),("false_alarm","hit"))[flag][alive]
        case=dict(rank=rank,seed=seed,carriers=counts["carriers"],living=source["active"],
                  flag=flag,status=status,original=alive,original_third=int(int(r["third"])>0))
        cases.append((case,rows,sha256(raw).hexdigest()))
    return cases


def customize(cu,level,opening,alt):
    # Standard driver, including both native-state snapshots. Save the unmodified
    # challenge entry and only fork additional worlds after all 36 control rows.
    validation.snapshot(cu,level,opening,alt)
    path=opening/"long.cpp"
    src=run.replace(path,path.read_text(),"    m.emit();","    std::cout<<env.seed<<','; m.emit();")
    src=run.replace(path,src,"    w.pool=false;","""    w.pool=false;
    assert(!solo && arm=="pool128" && gate::duration==2400 &&
           z->w.header()[kNextAbsoluteTick]==57600 && z->live());
    const auto source=std::make_unique<Arena>(*z);
    const auto observer=w;""")
    anchor="    return std::cout.flush() ? 0 : 1;"
    extra="""    for (unsigned field:{KEYS}) {
        const Habitat alternate(field,interleaved,2,limit,60);
        for (std::string mode:{"hard","third"}) {
            auto copy=std::make_unique<Arena>(*source);
            auto b=observer;
            for (int i=1;i<=4;++i) window(seed,arm,*copy,b,alternate,mode,i,nullptr);
        }
    }
""".replace("KEYS",",".join(f"{key}u" for key in FIELDS))
    path.write_text(run.replace(path,src,anchor,extra+anchor))


def simulate(exe,reference_case):
    case,base,digest=reference_case
    seed=case["seed"]
    arm,duration=follow.config(validation.ARM)
    with tempfile.TemporaryDirectory() as work:
        prefix=Path(work)/"history"
        p=subprocess.run([exe,prefix],input=f"{seed} {arm} {duration}\n",
                         text=True,capture_output=True,check=True)
        opening=sha256(prefix.read_bytes()).hexdigest()
        source=sha256((Path(work)/"history.source").read_bytes()).hexdigest()
        rows=[[r[0],source,opening,*r[1:]] for r in csv.reader(p.stdout.splitlines())]
        require(source==digest and len(rows)==len(base)+len(EXTRA) and
                rows[:len(base)]==[[str(seed),digest,*r] for r in base],"native replay disagrees")
        return rows


def launch(root,jobs):
    require(jobs>=1,"invalid worker count")
    cases=reference(root)
    root.mkdir(parents=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe=run.build(Path(work),source=run.HERE/"long.cpp",customize=customize)
        with (root/"panel.csv").open("x",newline="") as out:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(HEADER)
            for i,rows in enumerate(pool.map(lambda case:simulate(exe,case),cases),1):
                writer.writerows(rows)
                out.flush()
                print(i,cases[i-1][0]["seed"],round(time.monotonic()-start,1),flush=True)


def compare(table):
    changed=first=0
    for part in range(1,5):
        real,copy=(table[phase,part] for phase in PHASES)
        changed+=copy["altered"]
        if any(real[k]!=copy[k] for k in real if k not in long_analysis.AUDITS):
            require(changed,"different observations before a changed score")
            first=first or part
    row=dict(changed=changed,first_different=first)
    for name,phase in zip(("intact","third"),PHASES,strict=True):
        end=table[phase,4]["active"]
        row[name]=int(end>0)
        row[name+"_end"]=end
        for field in ("ticks","decisions","births"):
            row[name+"_"+field]=sum(table[phase,i][field] for i in range(1,5))
    return row


def paired(rows):
    n=len(rows)
    real=sum(r["intact"] for r in rows)
    third=sum(r["third"] for r in rows)
    both=sum(r["intact"]*r["third"] for r in rows)
    return dict(pairs=n,intact=real,third=third,only_intact=real-both,
                only_third=third-both,both=both,neither=n-real-third+both)


def histories(reader,case,base,digest):
    seed=case["seed"]
    control=[[str(seed),digest,*r] for r in base]
    require([next(reader,None) for _ in control]==control,"replay observations or digest")
    schedule=follow.SPEC[:24]+[(phase,i) for phase in PHASES for i in range(1,5)]
    for key in FIELDS:
        block=[next(reader,[]) for _ in range(8)]
        require(all(r[:2]==[str(key),digest] for r in block),"wrong field or challenge source")
        table=long_analysis.validate(seed,validation.ARM,base[:24]+[r[2:] for r in block],
                                     spec=schedule)
        yield dict(**case,field=key,**compare(table))


GROUPS={"all":lambda r:True,
        "flagged":lambda r:r["flag"]==1,
        "below":lambda r:r["flag"]==0,
        "hit":lambda r:r["status"]=="hit",
        "false_alarm":lambda r:r["status"]=="false_alarm",
        "miss":lambda r:r["status"]=="miss",
        "ranks_9_16":lambda r:9<=r["rank"]<=16}


def summarize(rows):
    return [dict(group=name,populations=len({r["seed"] for r in rows if member(r)}),
                 **paired([r for r in rows if member(r)])) for name,member in GROUPS.items()]


def analyze(root,out):
    episodes=[]
    populations=[]
    with (root/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==HEADER,"unexpected header")
        for case,base,digest in reference(root):
            rows=list(histories(reader,case,base,digest))
            episodes.extend(rows)
            populations.append(dict(**case,**paired(rows),
                                intact_mask="".join(str(r["intact"]) for r in rows),
                                third_mask="".join(str(r["third"]) for r in rows)))
        require(next(reader,None) is None,"trailing histories")
    outputs=[]
    for f in FIELDS:
        records=[r for r in episodes if r["field"]==f]
        require(len(records)==16 and len({r["seed"] for r in records})==16,"field coverage")
        outputs.extend(dict(field=f,**r) for r in summarize(records))
    out.mkdir(parents=True)
    write(out/"episodes.csv",episodes)
    write(out/"populations.csv",populations)
    write(out/"groups.csv",summarize(episodes))
    write(out/"fields.csv",outputs)


def verify(root):
    with tempfile.TemporaryDirectory() as work:
        result=Path(work)/"res"
        analyze(root,result)
        stored=root/"res"
        require({p.name for p in result.iterdir()}=={p.name for p in stored.iterdir()},"field tables")
        for path in result.iterdir():
            require(path.read_bytes()==(stored/path.name).read_bytes(),"changed fields "+path.name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="fields directory inside filters")
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify(args.root)
    else:
        launch(args.root,args.jobs)
        analyze(args.root,args.root/"res")
