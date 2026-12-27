"""An unbroken native-row extension from tick zero, with independent tape checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
if not __package__:
    sys.path.insert(0,str(REPO))
from examples.research.duet.experience import from_zero as f
from examples.research.duet.experience.upkeep import analyze as a, run as base

SEEDS = (3310814471,3312321937,3332869354,3356398932)
KEYS = [(s,r,p) for s in SEEDS for r in ("121","111") for p in (128,0)]
HEADER = ["period","lag","paid","third",*f.study.HEADER]
FORK = "period mode ticks active births decisions altered fees".split()


def read(file):
    with file.open(newline="") as src:
        return list(csv.reader(src))


def build(tmp, direct=False):
    if not direct:
        return base.build(tmp,src=HERE/"history.cpp")
    f.alternative(tmp)
    cu = tmp/"engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu"
    old = b"int next_energy = static_cast<int>(energy[slot]) - 1;"
    blob = cu.read_bytes()
    a.require(blob.count(old)==1,"energy expression")
    cu.write_bytes(blob.replace(old,old[:-1]+b" - direct_fee[slot];"))
    exe = tmp/"direct"
    subprocess.run(["g++","-std=c++20","-O2","-fno-strict-aliasing","-ftrivial-auto-var-init=pattern",
                    "-DDUET_UNITS=2","-DNATIVE_INTERCEPT=1","-DUPKEEP_DIRECT",
                    tmp/HERE.relative_to(REPO)/"history.cpp","-o",exe],check=True)
    return exe


def validate(key,rows,branches,previous=None):
    seed,route,price = key
    gain = int(seed!=3332869354)
    a.require(len(rows)==84 and len(branches)==4,"row counts")
    original = [row[4:] for row in rows[:28]]
    f.study.validate(seed,original,gain)
    if previous:
        with previous.open(newline="") as data:
            cache = csv.reader(data)
            a.require(next(cache,None)==f.study.HEADER,"previous header")
            expected = [v for v in cache if v[:2]==[str(seed),str(gain)] and v[2] in ("source","hard")]
        a.require(original==expected,"past run differs")
    if seed==f.SEED:
        data = "\n".join(",".join(r) for r in [f.study.HEADER,*original])+"\n"
        a.require(sha256(data.encode()).hexdigest()==f.ROWS,"original measurement digest")
    at,prev,born = 0,256,0
    decoded = []
    for j,row in enumerate(rows):
        period,k = divmod(j,28)
        a.require(len(row)==len(HEADER) and row[:2]==[str(period+1),route[period]] and
                  row[4:8]==[str(seed),str(gain),"source" if k<24 else "hard",str(k+1 if k<24 else k-23)],
                  "history identity")
        v = {field:int(x) for field,x in zip(HEADER,row) if field!="phase"}
        n,t,d,b = (v[x] for x in ("active","ticks","decisions","births"))
        duration = 2400 if k<24 else 3600
        a.require(min(v.values())>=0 and at==v["start"] and t<=duration and bool(prev)==bool(t)
                  and (not n or t==duration) and t<=d<=512*t and n<=min(512,prev+b)
                  and v["breeders"]<=b<=d//2 and born+b==v["born"] and v["third"]<=v["deep"]<=n
                  and (v["lag"]==1 or v["third"]==v["deep"]) and v["paid"]<=d
                  and (period and price or not v["paid"]) and v["probes"]<=v["checks"]<=d
                  and v["favors"]+v["avoids"]+v["same"]==v["probes"],"trajectory integrity")
        at,prev,born = at+t,n,born+b
        decoded.append(v)
    for i,branch in enumerate(branches):
        a.require(len(branch)==len(FORK) and branch[:2]==[str(2+i//2),("short","target")[i%2]],"copy identity")
        t,n,b,d,m,paid = map(int,branch[2:])
        living = decoded[51+28*(i//2)]["active"]
        a.require(0<=t<=14400 and bool(t)==bool(living) and 0<=n<=min(living+b,512)
                  and (not n or t==14400) and t<=d<=512*t and 0<=2*b<=d and
                  0<=m<=d and 0<=paid<=d and (price or not paid),"copy integrity")
    return decoded


def name(key):
    return "%s_%s_%s"%key


def run(exe,key,root,previous=None):
    seed,route,price = key
    gain = int(seed!=3332869354)
    dest = root/name(key)
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        args = [exe,tmp/"forks.csv"]
        if key==KEYS[0]:
            args.extend((tmp/"states.bin",tmp/"events.bin"))
        result = subprocess.run(args,input=f"{seed} {gain} {route} {price}\n".encode(),capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr[-400:])
        (dest/"path.csv").write_bytes((",".join(HEADER)+"\n").encode()+result.stdout)
        (dest/"copies.csv").write_bytes((",".join(FORK)+"\n").encode()+(tmp/"forks.csv").read_bytes())
        v = validate(key,read(dest/"path.csv")[1:],read(dest/"copies.csv")[1:],previous)
        if key==KEYS[0]:
            f.ledger(tmp,result.stderr.splitlines(),v,expected_count=85)
            ledger = (tmp/"ledger.csv").read_bytes()
            a.require(ledger.startswith((HERE.parent/"bias/ledger.csv").read_bytes()),"original states or events")
            (dest/"ledger.csv").write_bytes(ledger)
    return v


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--previous",type=Path)
    cli.add_argument("--direct",action="store_true")
    cli.add_argument("--all",action="store_true")
    cli.add_argument("--jobs",type=int,default=2)
    args = cli.parse_args()
    if args.direct and args.all:
        cli.error("--direct is limited to the primary replay")
    start = time.monotonic()
    keys = KEYS if args.all else KEYS[:1]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        exe = build(Path(tmp),args.direct)
        for key,rows in zip(keys,pool.map(lambda k:run(exe,k,args.out,args.previous), keys)):
            print(name(key),f"{time.monotonic()-start:.1f}s",flush=True)
            if key==KEYS[0]:
                from examples.research.duet.experience.native_return.analyze import check
                check(args.out/name(key))
                print("Verified all 85 boundaries together with choice and population tables.")
                print("All 29 previous state and event entries matched. Prior reduced intercept, CPU ecology.")
            for v in rows[27::28]:
                print("Completed",v["start"]+v["ticks"],"alive",v["active"],"depth 3+",v["third"],
                      "births",v["born"],flush=True)


if __name__=="__main__":
    main()
