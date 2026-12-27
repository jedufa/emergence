"""Replay a selected independent-founder pair. No GPU or saved agents required."""
import argparse
from base64 import b64encode
import csv
from hashlib import sha256
import json
from pathlib import Path
from struct import iter_unpack, unpack_from
import subprocess
import sys
import tempfile
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.opening import run, analyze
from examples.research.duet.experience.upkeep.run import require

PAIR=(0,2400)
SEED=4120010332


def check_selection(panel):
    cases=analyze.read(panel)[0]
    seed=next(s for s in run.SEEDS if cases[s,"independent",2400]["alive4800"]
              and not cases[s,"independent",0]["alive4800"])
    require(seed==SEED,"wrong seed selection")
    with panel.open(newline="") as src:
        reader=csv.reader(src)
        next(reader)
        seed_col=run.HEADER.index("seed")
        return [r for r in reader if r[seed_col:seed_col+2]==[str(seed),"independent"]
                and int(r[run.HEADER.index("duration")]) in PAIR]


def blocks(blob):
    cursor=0
    data=memoryview(blob)
    while cursor<len(data):
        require(cursor+8<=len(data),"truncated header")
        step,n,b,d=unpack_from("<4H",data,cursor)
        cursor+=8
        j=cursor+8*n
        k=j+b*6
        end=k+4*d
        require(n<=512 and b<=256 and d<=512 and end<=len(data),"truncated or oversized frame")
        yield (step,tuple(iter_unpack("<4H",data[cursor:j])),
               tuple(iter_unpack("<3H",data[j:k])),tuple(iter_unpack("<2H",data[k:end])))
        cursor=end


def adjacent(a,b):
    dx=abs(a%32-b%32)
    dy=abs(a//32-b//32)
    return min(dx,32-dx)+min(dy,32-dy)==1


def inspect(blob,opening,record):
    """Check all survivors, every birth and transfer and every recorded removal."""
    old={}
    total=0
    first=None
    first_rest=None
    after=None
    first_unit=None
    births=0
    by_window=[0,0]
    found=0
    last=0
    height={}
    start={}
    for i,(step,alive,born,gone) in enumerate(blocks(blob)):
        require(i==step and i<=4800 and (old or i==0),"step after extinction or time jump")
        total+=len(old)
        new={u:(s,e,t) for u,s,e,t in alive}
        require(len(new)==len(alive)==len({s for u,s,e,t in alive}),"site or ID reused")
        parents=set()
        seen={u for u,x,y in born}
        if i==0:
            require(not born and not gone and set(new)==set(range(1,257)),"founders")
            seen=set(new)
            height=dict.fromkeys(seen,0)
        else:
            require(len(gone)==len({u for u,s in gone}) and set(old)-new.keys()=={u for u,s in gone}
                    and all(s<1024 for u,s in gone),"death ledger")
            require(len(born)==len(seen) and new.keys()-old.keys()==seen and
                    seen==set(range(257+births,257+births+len(born))),"birth ledger")
            by_window[(step-1)//2400]+=len(born)
            births+=len(born)
        for u,x,y in sorted(born):
            require(x<y and x in old and y in old and x in new and y in new and
                    x not in parents and y not in parents,"invalid family")
            parents.update((x,y))
            a,b=new[x],new[y]
            require(adjacent(a[0],b[0]) and ((a[2]^b[2])&8) and
                    (adjacent(a[0],new[u][0]) or adjacent(b[0],new[u][0])),"incompatible or remote")
            choices=(a[2]&7,b[2]&7)
            require(min(a[1],b[1])+15>=60 and all(act==0 or
                    (act==5 and step<=opening) for act in choices),"threshold or action")
            height[u]=1+max(height[x],height[y])
            family=dict(step=step,child=u,parents=[x,y],actions=choices,site=new[u][0],
                        parent_sites=[a[0],b[0]],before=[old[x][1],old[y][1]],
                        ready=[a[1]+15,b[1]+15],after=[a[1],b[1]])
            first=first or family
            if choices==(0,0):
                first_rest=first_rest or family
            if step>2400:
                after=after or family
        for u,(site,e,t) in new.items():
            action=t&7
            intake=(t>>8)-7
            fee=(t>>7)&1
            width=(t>>4)&7
            require(site<1024 and 0<e<=32767 and width<=6 and -7<=intake<=7
                    and (not intake or action==5),"frame state")
            if u in seen:
                require(e==30 and action==7 and not fee and (step or not width),"birth balance or initial width")
                start[u]=step
                if width and first_unit is None:
                    first_unit=dict(step=step,id=u,width=width)
                continue
            s,amount,tag=old[u]
            require(action!=7 and (t&120)==(tag&120) and step-start[u]<=511,"age, trait or action")
            debit=amount-fee-(action!=0)+intake-(15 if u in parents else 0)-e
            if 1<=action<=4:
                dx,dy=((0,-1),(1,0),(0,1),(-1,0))[action-1]
                target=((s%32+dx)%32)+32*((s//32+dy)%32)
                require(site in (s,target) and debit>=1,"movement")
            else:
                require(debit==0 and s==site,"balance or displacement")
        if step==2400:
            found=len(new)
        last=step
        old=new
    require(first and first["step"]==record["first_birth"] and last==record["elapsed"] and
            found==record["alive2400"] and len(old)==record["alive4800"] and
            by_window==[record["births"],record["later_births"]] and
            first_unit and first_unit["step"]==record["first_unit"] and
            total==record["decisions"],"screen disagreement")
    return dict(duration=opening,last=last,first=first,first_rest=first_rest,ordinary=after,
                first_unit=first_unit,births=births,alive=len(old),decisions=total,
                height=max(height.values()),end_height=max((height[j] for j in old),default=0),
                frames_sha256=sha256(blob).hexdigest())


def parse(inputs,rows):
    require(len(rows)==4,"expected four screen rows")
    examples=[]
    for i,d in enumerate(PAIR):
        record=analyze.validate(SEED,"independent",d,rows[2*i:2*i+2])
        examples.append(inspect(inputs[d],d,record))
    xyz=zip(*(blocks(inputs[d]) for d in PAIR))
    first=next(x[0] for x,y in xyz if x!=y)
    require(first==examples[1]["first"]["step"]<examples[0]["first"]["step"],"unexpected divergence")
    return dict(seed=SEED,first_difference=first,worlds=examples)


def encode(blob):
    # Shuffle byte lanes before compression for a compact, lossless inline tape.
    return zlib.compress(blob[::2]+blob[1::2],6)


def decode(payload):
    raw=zlib.decompress(payload)
    out=bytearray(len(raw))
    out[::2],out[1::2]=raw[:len(raw)//2],raw[len(raw)//2:]
    return bytes(out)


def write(raw,work,out,*,panel=None):
    rows=[]
    for d in PAIR:
        digest=sha256((work/f"{d}.prefix").read_bytes()).hexdigest()
        rows.extend([[digest,*r] for r in csv.reader((work/f"{d}.txt").read_text().splitlines())])
    if panel:
        require(rows==check_selection(panel),"panel row mismatch")
    summary=parse(raw,rows)
    out.mkdir(parents=True)
    with (out/"screen.csv").open("x",newline="") as dst:
        csv.writer(dst,lineterminator="\n").writerows([run.HEADER,*rows])
    for d in PAIR:
        (out/f"{d}.z").write_bytes(encode(raw[d]))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


def generate(out,panel=None):
    with tempfile.TemporaryDirectory() as work:
        p=Path(work)
        exe=run.build(p,source=HERE/"trace.cpp")
        for d in PAIR:
            with (p/f"{d}.txt").open("w") as f:
                subprocess.run([exe,p/f"{d}.prefix",p/f"{d}.bin"],input=f"{SEED} {d}\n",
                               text=True,stdout=f,check=True)
        return write({d:(p/f"{d}.bin").read_bytes() for d in PAIR},p,out,panel=panel)


def verify(path,panel):
    with (path/"screen.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==run.HEADER and list(reader)==check_selection(panel),"screen rows")
    data={d:decode((path/f"{d}.z").read_bytes()) for d in PAIR}
    summary=parse(data,check_selection(panel))
    require(json.dumps(summary,indent=2)+"\n"==(path/"summary.json").read_text(),"trace mismatch")


def render(path,html):
    text=(HERE/"viewer.html").read_text()
    for d in PAIR:
        text=text.replace(f"__TAPE{d}__",b64encode((path/f"{d}.z").read_bytes()).decode())
    text=text.replace("__SUMMARY__",(path/"summary.json").read_text())
    html.write_text(text)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("html",type=Path)
    cli.add_argument("--panel",type=Path,help="optional exact panel comparison")
    cli.add_argument("--out",type=Path,help="new directory in which to retain tapes")
    args=cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        dest=args.out or Path(work)/"trace"
        result=generate(dest,args.panel)
        print(json.dumps(result,indent=2))
        render(dest,args.html)
