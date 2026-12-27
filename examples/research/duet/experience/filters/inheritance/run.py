"""Generate the inherited-allele panel, with no external data, on the W32 CPU."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import screen as s
from examples.research.duet.experience.opening import run as build, follow
from examples.research.duet.experience.origin_link import run as source
from examples.research.duet.experience.origin_link.trace import require

FIELDS = (s.SEED,*(4060000011+10193*i for i in range(8)))
UNDO = {"undoI":1,"undoR":2,"undoIR":3}
ARMS = (*s.MODES,"third",*UNDO)
CENSUS = ("field mode part live marked linked complete pattern overlap longest origins "
          "sites newborns passed lost restored").split()
PREFIX = "207b3a5dd60407c3d0a180b0d3e35d7abe33cce5bb725d2d82ded000305da924"


def edits():
    changes = defaultdict(list)
    with (HERE/"data/doses.csv").open(newline="") as src:
        for record in csv.DictReader(src):
            mode = record["mode"]
            for change in record["changes"].split():
                side,index,x,y = map(int,change.split("."))
                loc = s.PHYSICAL[index]
                group = 4
                if loc in (("input",2),("edge",2,0)):
                    group = 1
                if loc[:2]==("motor",1) or (mode=="invert" and group!=1):
                    group = 2
                changes[mode].append((int(record["uid"]),side,index,x,y,group))
    for mode in ("third",*UNDO):
        changes[mode] = changes["IR"]
    return changes


def execute(exe,path,seed,cases,changes,digest,prefix):
    """The executable always generates its source afresh before reading edit lists."""
    path.mkdir()
    with (path/"input").open("x") as f:
        print(seed,len(cases),file=f)
        for key,label in cases:
            print(key,label,len(changes[label]),int(label=="third"),UNDO.get(label,0),file=f)
            for edit in changes[label]:
                print(*edit,file=f)
    with (path/"input").open() as f, (path/"windows").open("x") as out, (path/"traces").open("x") as err:
        subprocess.run([exe,path/"prefix",path/"source"],stdin=f,stdout=out,stderr=err,check=True)
    return recover(path,cases,digest,prefix)


def recover(path,cases,digest,prefix):
    """Check all captured observations, including boundary()'s paired file offsets."""
    for name,value in (("source",digest),("prefix",prefix)):
        require(sha256((path/name).read_bytes()).hexdigest()==value,"wrong "+name)
    rows = list(csv.reader((path/"windows").read_text().splitlines()))
    traces = list(csv.reader((path/"traces").read_text().splitlines()))
    size = (path/"source").stat().st_size
    require(traces and traces.pop(0)==[f"{size} {size}"],"boundary offset")
    require(len(rows)==24+4*len(cases) and len(traces)==5*len(cases),"incomplete output")
    windows = []
    for i,(key,label) in enumerate(cases):
        for j in range(5):
            r = traces[5*i+j]
            require(len(r)==len(CENSUS) and r[:3]==[str(key),label,str(j)],"trace identity")
        for r in rows[24+i*4:28+i*4]:
            windows.append([key,label,prefix,*r])
    return [[prefix,*r] for r in rows[:24]],windows,traces


def save(path,header,rows):
    with path.open("x",newline="") as out:
        w = csv.writer(out,lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def launch(root,jobs,alt=False,exe=None):
    require(1<=jobs<=9,"worker bounds")
    root.mkdir()
    changes = edits()
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        tmp = Path(work)
        if exe is None:
            exe = build.build(tmp,"alt" if alt else "main",HERE/"lineage.cpp",customize=source.customize)
        def one(i):
            cases = [(key,mode) for key in FIELDS[i::jobs] for mode in ARMS]
            result = execute(exe,root/str(i),s.SEED,cases,changes,s.SOURCE,PREFIX)
            print("shard",i,"complete",round(time.monotonic()-start,1),flush=True)
            return result
        data = list(pool.map(one,range(jobs)))
    collate(root,data)


def collate(root,data):
    require(all(v[0]==data[0][0] for v in data),"different prefixes")
    windows = [v for k in FIELDS for _,rs,_ in data for v in rs if v[0]==k]
    traces = [v for k in FIELDS for _,_,rs in data for v in rs if int(v[0])==k]
    save(root/"development.csv",follow.HEADER,data[0][0])
    save(root/"windows.csv",["field","mode",*follow.HEADER],windows)
    save(root/"traces.csv",CENSUS,traces)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--alt",action="store_true")
    args = cli.parse_args()
    launch(args.out,args.jobs,args.alt)
