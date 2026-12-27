"""Alter only the point mutation stream of extra memory at high risk."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import comb
from pathlib import Path
import tempfile
import sys
import subprocess

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import confirm as c,records
from examples.research.duet.experience.origin_link.trace import require

r,s=c.r,c.s
MODES=("intact","varied","supplied","varied_third")
MASK={3930000053+12109*i:i+1 for i in range(1024)}
KEYS=list(MASK)
CONTROL=4180520973
META="mask found eligible draw0 draw1 changed checked other copy0 copy1 continuous".split()


def custom(cu,level,opening,alt):
    c.b.post.e.shadow_adapter(cu,level,opening,alt)
    path=opening.parent/"growth/genome.hpp"
    code=r.build.replace(path,path.read_text(),"struct WorldState : State {",
                         "unsigned point_mask{};\nstruct WorldState : State {")
    path.write_text(r.build.replace(path,code,"tally.point_changes+=s.mutate(key,",
        "auto altered=key;\n                altered.x^=point_mask;\n"
        "                tally.point_changes+=s.mutate(altered,"))


def simulate(root,jobs,keys,alt=False):
    require(not set(KEYS)&set(c.KEYS+c.b.NEW+c.b.u.FIELDS),"field collision")
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build.build(Path(work),"alt" if alt else "main",HERE/"streams.cpp",customize=custom)
        def one(i):
            path=root/str(i)
            path.mkdir()
            with (path/"windows").open("x") as out,(path/"log").open("x") as log:
                data=str(s.SEED)+"\n"+"".join(f"{k} {MASK.get(k,0)}\n" for k in keys[i::jobs])
                subprocess.run([exe,path/"prefix",path/"source",path],input=data,text=True,
                               stdout=out,stderr=log,check=True)
            print("finished",i,flush=True)
        list(pool.map(one,range(jobs)))


def recover(root,keys):
    results=[]
    for row,_,xs,logs in records.results(root,keys,MODES,True):
        births=0
        for i,rec in enumerate(logs):
            x=dict(zip(META,map(int,rec),strict=True))
            births+=xs[i]["births"]
            require(x["checked"]==2*births and x["other"]+x["copy0"]+x["copy1"]==2*xs[i]["active"]
                    and x["continuous"]<=x["copy1"],"physical count")
            if i:
                require(all(x[k]==prev[k] for k in META[:6]) and
                        all(not x[k] or prev[k] for k in META[7:]),"lost ancestry returns")
            prev=x
        row.update(x)
        row["trace"]=sha256("".join(",".join(rec)+"\n" for rec in logs).encode()).hexdigest()
        results.append(row)
    return records.ordered(results,keys,MODES)


def contrasts(groups):
    for arm,other in (("intact","varied"),("supplied","varied"),("varied","varied_third")):
        wins=len(groups[arm]-groups[other])
        losses=len(groups[other]-groups[arm])
        n=wins+losses
        p=min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n)
        yield dict(first=arm,second=other,wins=wins,losses=losses,ties=len(KEYS)-n,p=p,
                   adjusted=min(1.,3*p),passed=int(3*p<0.05))


def audit(rows):
    records.validate(rows,KEYS,MODES)
    groups={m:set() for m in MODES}
    for x in rows:
        mode=x["arm"]
        key=int(x["field"])
        v={k:int(x[k]) for k in META}
        require(v["mask"]==(0 if mode=="intact" else MASK[key]) and
                0<=v["eligible"]<=v["found"]<=1 and abs(v["draw0"])<=1 and abs(v["draw1"])<=1 and
                v["changed"]==int(mode=="supplied" and v["draw1"]!=1 and v["eligible"]) and
                v["checked"]==2*int(x["births"]) and len(x["trace"])==64 and
                v["other"]+v["copy0"]+v["copy1"]==2*int(x["live"]) and
                min(v["other"],v["copy0"],v["copy1"])>=0 and 0<=v["continuous"]<=v["copy1"],
                "event or terminal ancestry")
        if int(x["live"]):
            groups[mode].add(key)
        if mode=="intact":
            require((v["draw0"],v["draw1"])==(0,1),"original draw")
        elif mode=="varied":
            raw=x
        elif mode=="supplied":
            require(all(str(raw[k])==str(x[k]) for k in META[:5]),"pre-intervention mismatch")
            if not v["changed"]:
                records.check_control(x,raw)
    for m in MODES:
        cases=[x for x in rows if x["arm"]==m]
        print(m,"eligible",sum(int(x["eligible"]) for x in cases),"natural +1",
              sum(int(x["draw1"])==1 for x in cases),"survive",len(groups[m]),
              "survive with other draw",sum(int(x["draw1"])!=1 and int(x["live"])>0 for x in cases))
    return list(contrasts(groups))


def save(out,raw):
    rows=recover(raw,KEYS)
    tests=audit(rows)
    key=next((x["field"] for x in rows if x["arm"]=="varied" and x["live"]),KEYS[0])
    alt=raw/"alternate"
    simulate(alt,1,[key,CONTROL],True)
    check=recover(alt,[key,CONTROL])
    require(check[:4]==[x for x in rows if x["field"]==key],"changed alternate")
    for x in check[5:7]:
        records.check_control(x,check[4])
    historic=next(x for x in records.read(HERE/"confirm/episodes_0.csv")
                  if int(x["field"])==CONTROL and x["arm"]=="intact")
    for k in historic:
        if k not in ("trace","matched","modified"):
            require(str(check[4][k])==historic[k],"historic control "+k)
    print("verified alternate replay",key,"and mask zero",CONTROL)
    out.mkdir()
    for i in range(4):
        s.save(out/f"episodes_{i}.csv",rows[i*1024:(i+1)*1024])
    s.save(out/"controls.csv",check)
    s.save(out/"contrasts.csv",tests)


def verify(out):
    rows=[row for i in range(4) for row in records.read(out/f"episodes_{i}.csv")]
    stats=audit(rows)
    check=records.read(out/"controls.csv")
    key=next((int(x["field"]) for x in rows if x["arm"]=="varied" and int(x["live"])),KEYS[0])
    records.validate(check,[key,CONTROL],MODES)
    require(check[:4]==[x for x in rows if int(x["field"])==key],"replay mismatch")
    for x in check[5:7]:
        records.check_control(x,check[4])
    with tempfile.TemporaryDirectory() as work:
        fresh=Path(work)/"contrasts.csv"
        s.save(fresh,stats)
        require(fresh.read_bytes()==(out/"contrasts.csv").read_bytes(),"test drift")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--jobs",type=int,default=4)
    args=cli.parse_args()
    if args.run:
        require(args.raw is not None,"specify --raw")
        simulate(args.raw,args.jobs,KEYS)
    if args.raw:
        save(args.out,args.raw)
    else:
        verify(args.out)
