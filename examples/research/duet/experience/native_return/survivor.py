"""Solo replay of the selected 216,000-tick history without forks or stored populations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.native_return import run as r
from examples.research.duet.experience.upkeep import analyze as a

SEED=3356398932
HEADER="tick parity n cases pp pn np nn".split()


def hashes(directory):
    return {f:sha256((directory/f).read_bytes()).hexdigest() for f in ("path.csv","assay.csv","ledger.csv")}


def replay(exe,route,d,context=False):
    a.require(route in ("121","111"),"route")
    d.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        result=subprocess.run([exe,tmp/"assay",tmp/"states.bin",tmp/"events.bin","solo",
                               *([d/"context.raw"] if context else [])],
                              input=f"{SEED} 1 {route} 0\n".encode(),capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr[-400:])
        (d/"path.csv").write_bytes((",".join(r.HEADER)+"\n").encode()+result.stdout)
        (d/"assay.csv").write_bytes((",".join(HEADER)+"\n").encode()+(tmp/"assay").read_bytes())
        decoded=[{k:int(x) for k,x in zip(r.HEADER,row,strict=True) if k!="phase"}
                 for row in r.read(d/"path.csv")[1:]]
        r.f.ledger(tmp,result.stderr.splitlines(),decoded,expected_count=85)
        (d/"ledger.csv").write_bytes((tmp/"ledger.csv").read_bytes())


def score(route,d,reference=None):
    if reference:
        a.require((d/"path.csv").read_bytes()==(reference/"path.csv").read_bytes(),"intact path differs")
    rows,tests,ledger=[r.read(d/file) for file in ("path.csv","assay.csv","ledger.csv")]
    a.require(rows[0]==r.HEADER and tests[0]==HEADER and ledger[0]==r.f.COLUMNS and
              len(rows)==85 and len(tests)==169 and len(ledger)==86,"length or columns")
    a.require(ledger[1][0]=="0" and int(ledger[1][2])==0,"founder")
    events=0
    data=[]
    for i,raw in enumerate(rows[1:]):
        p,l=divmod(i,28)
        tick=72000*p+min(24,l+1)*2400+max(0,l-23)*3600
        v=dict(zip(r.HEADER,raw,strict=True))
        events+=int(ledger[i+2][2])
        size=int(v["active"])
        a.require(0<size<=512 and int(v["seed"])==SEED and v["lag"]==route[p] and
                  v["constant"]=="1" and int(v["start"])+int(v["ticks"])==tick and
                  int(ledger[i+2][0])==tick and events==2*int(v["born"])+256-size,"clock or events")
        counts=[]
        for parity in (0,1):
            t,q,n,c,*tally=map(int,tests[1+i*2+parity])
            a.require((t,q,n,c)==(tick,parity,size,48*size) and len(tally)==4 and
                      0<=min(tally)<=max(tally)<=c,"score context")
            counts.append(tally)
        for parity,values in enumerate(counts+[[sum(xs) for xs in zip(*counts)]]):
            pp,pn,np,nn=values
            cases=(2 if parity==2 else 1)*48*size
            data.append(dict(route=route,tick=tick,parity="both" if parity==2 else str(parity),
                             living=size,births=int(v["born"]),third=int(v["third"]),cases=cases,
                             early=a.ratio(pp+pn-np-nn,2*cases),recent=a.ratio(pp+np-pn-nn,2*cases),
                             preference=a.ratio(pn-np,cases)))
    return data


def check(route,d,reference=None):
    a.require(hashes(d)==json.loads((HERE/"survivor.json").read_text())[route],
              "different trajectory, cases or state and lifecycle ledger")
    return score(route,d,reference)


def analyze(root,out):
    combined=[]
    for route in ("121","111"):
        d=root/"solo"/route
        ref=root/"runs"/r.name((SEED,route,0))
        data=check(route,d,ref)
        combined.extend(data)
        if route=="121":
            a.require(hashes(root/"solo/direct")==hashes(d),"direct feature implementation")
    for filename,count in (("path.csv",29),("ledger.csv",30),("assay.csv",57)):
        first,second=[r.read(root/"solo"/route/filename) for route in ("121","111")]
        a.require(first[:count]==second[:count],"unshared prefix")
    out.mkdir(parents=True)
    a.write(out/"scores.csv",combined)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--control",action="store_true",help="stay under ordinary food timing")
    cli.add_argument("--direct",action="store_true",help="apply the reduced constant in a temporary kernel")
    args=cli.parse_args()
    route="111" if args.control else "121"
    print("Selected survivor. Native W32 initialization, modified CPU rules, no storage fee.")
    print("Starting",SEED,"route",route,"with no memory genes.",flush=True)
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        d=args.out or tmp/"history"
        replay(r.build(tmp,args.direct),route,d)
        data=check(route,d)
        a.write(d/"scores.csv",data)
        print("  Tick    Alive   Births   Depth 3+   Earlier   Recent   Preference")
        for v in data:
            if v["parity"]=="both" and not v["tick"]%72000:
                print(f'{v["tick"]:6} {v["living"]:8} {v["births"]:8} {v["third"]:10}',
                      *(f'{float(v[k]):+9.3f}' for k in ("early","recent","preference")))
        print("All 84 observations, 168 parity tests and 85 state and event entries matched.")


if __name__=="__main__":
    main()
