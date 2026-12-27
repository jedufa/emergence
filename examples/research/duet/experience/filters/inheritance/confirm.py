"""Fresh field confirmation of newborn intervention and age dependency."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path
import tempfile
import sys
import subprocess

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import first_birth as b,records
from examples.research.duet.experience.origin_link.trace import require

r,s=b.r,b.s
MODES=(*b.MODES,"isolated_third")
KEYS=[4180000031+13709*i for i in range(512)]


def custom(cu,level,opening,alt):
    b.post.e.shadow_adapter(cu,level,opening,alt)
    path=opening.parent/"filters/inheritance/first_birth.cpp"
    code=path.read_text()
    for before,after in [("arm<5","arm<6"),(">(source,arm);",">(source,arm==5 ? 3 : arm);"),
                         ('field,"hard",j','field,arm==5 ? "third":"hard",j'),
                         ("<<arm<<','<<part","<<(restricted ? 5 : arm)<<','<<part"),
                         ("int arm,found","bool restricted{};\n    int arm,found"),
                         ("            for (int j=1;j<=4;++j) {",
                          "            w->restricted=(arm==5);\n            for (int j=1;j<=4;++j) {")]:
        code=r.build.replace(path,code,before,after)
    path.write_text(code)


def simulate(root,jobs,keys,alt=False):
    require(not set(keys)&set(b.NEW+b.u.FIELDS),"field collision")
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build.build(Path(work),"alt" if alt else "main",HERE/"first_birth.cpp",customize=custom)
        def one(i):
            path=root/str(i)
            path.mkdir()
            with (path/"windows").open("x") as out,(path/"log").open("x") as log:
                data=" ".join(map(str,[s.SEED,*keys[i::jobs]]))+"\n"
                subprocess.run([exe,path/"prefix",path/"source",path],input=data,text=True,
                               stdout=out,stderr=log,check=True)
            print("finished",i,flush=True)
        list(pool.map(one,range(jobs)))


def recover(root,keys):
    results=[]
    for res,_,xs,logs in records.results(root,keys,MODES,True):
        arm=res["arm"]
        changes=int(arm in ("undo","relocate","isolated","isolated_third"))
        for i,rec in enumerate(logs):
            x=dict(zip(b.META,map(int,rec),strict=True))
            require(x["other"]+x["copy0"]+x["copy1"]==2*xs[i]["active"]
                    and x["continuous"]<=x["copy1"],"physical count")
            require(x["modified"]==changes*x["matched"] and
                    x["matched"]<=x["found"]<=1,"event targeting")
            if i:
                require(all(x[k]==prev[k] for k in b.META[:3]) and
                        all(not x[k] or prev[k] for k in b.META[3:]),"lost ancestry returns")
            prev=x
        res.update(x)
        res["trace"]=b.sha256("".join(",".join(rec)+"\n" for rec in logs).encode()).hexdigest()
        results.append(res)
    return records.ordered(results,keys,MODES)


def contrasts(rows):
    by_key={(int(v["field"]),v["arm"]):int(v["live"])>0 for v in rows}
    for arm,other in (("intact","undo"),("relocate","intact"),("isolated","frozen"),
                      ("isolated","isolated_third")):
        wins=sum(by_key[k,arm] and not by_key[k,other] for k in KEYS)
        losses=sum(by_key[k,other] and not by_key[k,arm] for k in KEYS)
        n=wins+losses
        p=min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n)
        yield dict(first=arm,second=other,wins=wins,losses=losses,ties=len(KEYS)-n,p=p,
                   adjusted=min(1.,4*p),passed=int(4*p<0.05))


def audit(rows):
    records.validate(rows,KEYS,MODES)
    for x in rows:
        mode=x["arm"]
        changes=int(mode in ("undo","relocate","isolated","isolated_third"))
        require(int(x["other"])+int(x["copy0"])+int(x["copy1"])==2*int(x["live"]) and
                0<=int(x["continuous"])<=int(x["copy1"]) and
                0<=int(x["matched"])<=int(x["found"])<=1 and
                int(x["modified"])==changes*int(x["matched"]) and len(x["trace"])==64,
                "event or terminal ancestry")
    for mode in MODES:
        cases=[x for x in rows if x["arm"]==mode]
        print(mode,len(cases),sum(int(x["matched"]) for x in cases),sum(int(x["live"])>0 for x in cases),
              sum(int(x["copy1"])>0 for x in cases),sum(int(x["copy0"])>0 for x in cases))
    return list(contrasts(rows))


def save(out,raw):
    rows=recover(raw,KEYS)
    tests=audit(rows)
    key=next((x["field"] for x in rows if x["arm"]=="intact" and x["live"]),KEYS[0])
    alt=raw/"alternate"
    simulate(alt,1,[key],True)
    require(recover(alt,[key])==[x for x in rows if x["field"]==key],"changed alternate")
    for k in ("windows","log"):
        for j in (d for d in raw.iterdir() if d.name.isnumeric()):
            if (j/f"{key}.0").exists():
                offset=KEYS.index(key)//sum(d.name.isnumeric() for d in raw.iterdir())
                start=24 if k=="windows" else 0
                chunk=(j/k).read_bytes().splitlines()[start+offset*24:start+(offset+1)*24]
                require(chunk==(alt/"0"/k).read_bytes().splitlines()[start:],"different raw control")
    print("verified alternate replay",key)
    out.mkdir()
    for i in range(3):
        s.save(out/f"episodes_{i}.csv",rows[i*1024:(i+1)*1024])
    s.save(out/"contrasts.csv",tests)


def verify(out):
    rows=[row for i in range(3) for row in records.read(out/f"episodes_{i}.csv")]
    stats=audit(rows)
    with tempfile.TemporaryDirectory() as work:
        fresh=Path(work)/"contrasts.csv"
        s.save(fresh,stats)
        require(fresh.read_bytes()==(out/"contrasts.csv").read_bytes(),"test drift")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--jobs",type=int,default=5)
    args=cli.parse_args()
    if args.run:
        require(args.raw is not None,"specify --raw")
        simulate(args.raw,args.jobs,KEYS)
    if args.raw:
        save(args.out,args.raw)
    else:
        verify(args.out)
