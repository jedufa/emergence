"""Reproduce the continuous random-policy trajectory. No checkpoints, saved agents or feedback."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.random_pair.run import HEADER, a

SEED=4011361055
MODES=("ABA","fixed","AAA","fork","long")


def read(path):
    with path.open(newline="") as src:
        return list(csv.reader(src))


def timing(mode):
    for period in (1,2,3):
        label="A" if period!=2 or mode=="AAA" else "B"
        warm=72 if period==3 and mode=="long" else 24
        at=(period-1)*72000
        for i in range(warm+4):
            mild=i<warm
            phase="source" if mild else "hard"
            price=144 if mild and (mode!="fixed" or period==1) else 384
            at+=2400 if mild else 3600
            yield period,label,at,phase,i+1 if mild else i+1-warm,price


def preference(r):
    n,cases,pp,pn,np,nn=map(int,r[3:])
    a.require(cases==48*n and 0<=n<=512 and min(pp,pn,np,nn)>=0 and
              max(pp,pn,np,nn)<=cases, "assay counts")
    return (pn-np)/cases if cases else None


def marginals(row):
    # Descriptive decomposition. Flip each harvest while averaging the other.
    n,pp,pn,np,nn=map(int,row[4:])
    return ((pp+pn-np-nn)/(2*n),(pp+np-pn-nn)/(2*n)) if n else (None,None)


def audit(directory,mode,reference=None):
    rows,assays,roots=[read(directory/(s+".raw")) for s in ("path","assay","ancestry")]
    steps=list(timing(mode))
    a.require(len(steps)==len(rows)==len(roots) and 2*len(steps)==len(assays),"episode length")
    if reference is not None:
        a.require([r[3:] for r in rows[:28]]==read(reference)[1:],"unmatched first period")
    previous,at,births,grand,depth=256,0,0,0,0
    history=[]
    for i,((period,label,t,phase,part,risk),raw,root) in enumerate(zip(steps,rows,roots)):
        a.require(len(raw)==3+len(HEADER) and raw[:4]==[str(period),label,str(t),"127"]
                  and raw[7:12]==[str(risk),str(SEED),"near",phase,str(part)],"window identity")
        r={k:int(x) for k,x in zip(HEADER,raw[3:]) if k not in ("arm","phase")}
        active,actual=r["active"],r["ticks"]
        a.require(at==r["start"] and 0<=actual<=t-at and bool(actual)==bool(previous)
                  and 0<=active<=min(512,previous+r["births"]) and (not active or at+actual==t)
                  and r["deep"]<=r["wide"]<=active and 0<=r["breeders"]<=r["births"]
                  and 0<=r["paid"]==r["billed"]<=r["decisions"] and not r["empty_payers"]
                  and r["probes"]<=r["checks"]==r["audited"]<=r["decisions"],"demography")
        a.require(len(root)==11 and root[0]==str(t) and root[1:4]==raw[4:7],"pedigree key")
        births+=r["births"]
        a.require(int(root[4])==births and 0<=r["grand"]-grand<=r["births"] and
                  depth<=int(root[5])<=births and int(root[6])<=int(root[5]),"birth counts")
        any_root,all_root=(int(x,2) for x in root[9:])
        a.require((any_root&all_root)==all_root and any_root.bit_count()==int(root[7]) and
                  all_root.bit_count()==int(root[8]) and bool(active)==bool(any_root),"ancestry")
        scores=[]
        for j,policy in enumerate(("own","fixed")):
            row=assays[2*i+j]
            a.require(row[:4]==[str(SEED),str(t),policy,str(active)],"context")
            scores.append(preference(row))
            if not j:
                earlier,recent=marginals(row)
        at+=actual
        grand=r["grand"]
        depth=int(root[5])
        previous=active
        history.append(dict(mode=mode,period=period,regime=label,tick=t,completed=at,risk=risk,
                            active=active,earnings=r["earned"]-r["lost"],decisions=r["decisions"],
                            births=r["births"],births_total=births,ancestry=depth,deep=r["deep"],
                            width=a.ratio(r["power"],active),fees=r["paid"],own=scores[0],fixed=scores[1],
                            earlier=earlier,recent=recent))
    return history


def sustained(rows):
    for period,sign in enumerate((1,-1,1),1):
        block=[r for r in rows if r["period"]==period][-2:]
        if len(block)!=2 or not all(r["active"] and r["own"]*sign>.10 for r in block):
            return False
    return True


def digests(directory):
    return {f:sha256((directory/(f+".raw")).read_bytes()).hexdigest()
            for f in ("path","assay","ancestry","forks")}


def check(directory,mode,reference=None):
    expected=json.loads((HERE/"expected.json").read_text())
    a.require(digests(directory)==expected[mode],"trajectory, choice assay or ancestry mismatch")
    return audit(directory,mode,reference)


def build(directory,src="path.cpp"):
    exe=directory/"sim"
    subprocess.run(["g++","-std=c++20","-DDUET_UNITS=2","-O3","-fno-strict-aliasing",HERE/src,
                    "-o",exe],check=True)
    return exe


def simulate(directory,mode,exe):
    directory.mkdir(parents=True)
    with (directory/"path.raw").open("xb") as out:
        subprocess.run([exe,mode,directory/"assay.raw",directory/"ancestry.raw",
                        directory/"forks.raw"],stdout=out,check=True)
    return check(directory,mode)


def describe(rows):
    print("Signed preference compares gathering on gain then loss to loss then gain.")
    print("Positive favors the earlier gain. Negative favors the latest.")
    print(" Scheduled   Completed   Alive    Births     Own    Reference")
    for i,r in enumerate(rows):
        if i+1==len(rows) or rows[i+1]["period"]!=r["period"]:
            scores=" ".join(f"{r[x]:>+9.3f}" if r["active"] else "      n/a" for x in ("own","fixed"))
            print(f'{r["tick"]:>10,} {r["completed"]:>11,} {r["active"]:>7} {r["births_total"]:>9,} {scores}')
    print("Matched all recorded windows, both inherited-policy assays and the pedigree summaries.")
    print("Sustained + / - / + response:",sustained(rows))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--mode",choices=MODES,default="long")
    args=cli.parse_args()
    print("Selected after inspection. Zero initial added loci. Replaying seed",SEED,"mode",args.mode,flush=True)
    with tempfile.TemporaryDirectory() as work:
        path=args.out or Path(work)/"history"
        rows=simulate(path,args.mode,build(Path(work)))
        a.write(path/"windows.csv",rows)
        describe(rows)


if __name__=="__main__":
    main()
