"""One edited birth on one retrospectively selected native W32 trajectory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.bias import study as bias

SEED=3310814471
FRESH=tuple(2030000051+2203*i for i in range(32))
ARMS=("intact","prevent","sham")
EXTRA=("arm weather seen original retained pre_negative pre_exact later first_later tag_later "
       "first_tag negative exact tagged unchanged minus expressed continuous carriers").split()
HEADER=EXTRA+bias.HEADER
DIGEST="8d9e7840af7de78f1e1c6ecccca524e6dff0863385e59fdf72320eb45aa5e9b6"
FLAGS=["g++","-std=c++20","-O3","-fno-strict-aliasing","-DDUET_UNITS=2"]


def archive(rows,path):
    raw="".join(",".join(r)+"\n" for r in rows).encode()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("intact replay differs from archived native evidence")
    if path:
        with path.open() as f:
            if next(csv.reader(f))!=bias.HEADER:
                raise ValueError("wrong archive header")
            selected=[r for r in csv.reader(f) if r[:2]==[str(SEED),"1"]]
        if selected!=rows:
            raise ValueError("wrong selected historical rows")


def parse(row,arm,weather):
    if len(row)!=len(HEADER) or row[:2]!=[arm,str(weather)]:
        raise ValueError("incorrect width or weather key")
    x={k:int(v) if k not in ("arm","phase") else v for k,v in zip(HEADER,row)}
    after=x["start"]+x["ticks"]>=49926
    if (x["seen"]!=int(after) or x["original"]!=-1 or
            x["retained"]!=(0 if after and arm=="prevent" else -1) or
            x["pre_negative"]!=(11 if after else -1) or x["pre_exact"]!=(11 if after else -1)):
        raise ValueError("wrong intervention")
    alive=x["active"]
    if (min(x[k] for k in EXTRA[7:])<0 or x["negative"]>alive or x["exact"]>2*alive or
            not x["carriers"]<=x["tagged"]<=2*x["carriers"]<=2*alive or
            x["minus"]>min(x["tagged"],x["exact"]) or
            x["expressed"]>min(x["tagged"],2*x["negative"]) or
            max(x["continuous"],x["unchanged"])>x["tagged"] or
            (arm=="prevent" and x["continuous"]) or
            (arm!="prevent" and x["unchanged"]>min(x["minus"],x["continuous"])) or
            x["tag_later"]>x["later"] or (not after and (x["later"] or x["tagged"]))):
        raise ValueError("impossible lineage census")
    for count,first in (("later","first_later"),("tag_later","first_tag")):
        if bool(x[count])!=bool(x[first]) or (x[first] and not 49926<=x[first]<=x["start"]+x["ticks"]):
            raise ValueError("impossible recurrence")
    return x


def validate(rows,reference=None):
    it=iter(rows)
    panel={}
    for arm in ARMS:
        history=[next(it,[]) for _ in range(32)]
        for row in history:
            x=parse(row,arm,SEED)
            k=arm,SEED,x["phase"],x["part"]
            if k in panel:
                raise ValueError("duplicate branch")
            panel[k]=x
        archived=[r[len(EXTRA):] for r in history]
        if arm=="intact":
            archive(archived,reference)
            expected=history
        if arm=="sham" and [r[1:] for r in history]!=[r[1:] for r in expected]:
            raise ValueError("sham differs from original")
        if arm=="prevent" and any(a[1:]!=b[1:] for a,b in zip(history[:20],expected[:20])):
            raise ValueError("intervention changed an earlier window")
        bias.e.validate((SEED,"1"),[r[:12]+r[15:] for r in archived],False)
        bias.validate(SEED,archived[:24]+archived[-4:],1)
        if arm=="sham":
            continue
        for weather in FRESH:
            new=[next(it,[]) for _ in range(4)]
            for row in new:
                x=parse(row,arm,weather)
                panel[arm,weather,x["phase"],x["part"]]=x
            bias.validate(SEED,archived[:24]+[r[len(EXTRA):] for r in new],1)
    if next(it,None) is not None or len(panel)!=352:
        raise ValueError("unexpected rows")
    for (arm,weather,phase,i),x in panel.items():
        prev=panel[arm,weather,phase,i-1] if i>1 else (
            panel[arm,SEED,"source",24] if phase!="source" else None)
        if not prev:
            continue
        if (x["later"]<prev["later"] or x["tag_later"]<prev["tag_later"] or
                (prev["seen"] and not prev["tagged"] and x["tagged"]) or
                (prev["seen"] and not prev["continuous"] and x["continuous"]) or
                any(prev[k] and x[k]!=prev[k] for k in ("first_later","first_tag"))):
            raise ValueError("broken tag or recurrence chronology")
    return panel


def summarize(panel):
    for arm in ARMS:
        for weather in (SEED,*(() if arm=="sham" else FRESH)):
            for mode in (("short","hard") if weather==SEED else ("hard",)):
                rows=[panel[arm,weather,mode,i] for i in range(1,5)]
                last=rows[-1]
                def total(k):
                    return sum(x[k] for x in rows)
                yield dict(arm=arm,weather=weather,mode=mode,active=last["active"],
                           ticks=total("ticks"),breeders=total("breeders"),
                           final_breeders=last["breeders"],births=total("births"),
                           net=total("earned")-total("lost"),decisions=total("decisions"),
                           probes=total("probes"),favors=total("favors"),avoids=total("avoids"),
                           **{k:last[k] for k in EXTRA[7:]})


def run(root,jobs):
    root.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=root.resolve()) as tmp:
        exe=Path(tmp)/"edge"
        subprocess.run(FLAGS+[HERE/"edge.cpp","-o",exe],check=True)
        def one(i):
            raw=subprocess.check_output([exe],input=str(i)+"\n",text=True)
            return list(csv.reader(raw.splitlines()))
        with ThreadPoolExecutor(jobs) as pool:
            return [r for part in pool.map(one,range(len(ARMS))) for r in part]


def emit(file,records):
    writer=csv.DictWriter(file,fieldnames=list(records[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--bias",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--jobs",choices=(1,2),type=int,default=2)
    args=p.parse_args()
    path=args.root/"panel.csv"
    summary=args.root/"summary.csv"
    if args.read:
        with path.open() as f:
            reader=csv.reader(f)
            if next(reader,None)!=HEADER:
                raise ValueError("wrong header")
            rows=list(reader)
    else:
        if path.exists() or summary.exists():
            p.error("choose a new output directory or use --read")
        rows=run(args.root,args.jobs)
    records=list(summarize(validate(rows,args.bias)))
    if not args.read:
        with path.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(rows)
        with summary.open("x",newline="") as f:
            emit(f,records)
    emit(sys.stdout,records)


if __name__=="__main__":
    main()
