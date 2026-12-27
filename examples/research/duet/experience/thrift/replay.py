"""One expensive world from empty memory to 230,400 ticks. No checkpoint is read."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.upkeep import analyze as a, run

SEED = 3710088572
HASH = {
    "world": "04cb4eee74326ad66dfae572c1eeb6951752e53312f81348daf66ef87c0aca8c",
    "census": "a639b89f38dcf6c07cb105ecb1b0918a1e76217e42ecacdfac5e4d7aa3e5977f",
    "decision": "19ee4568632afb1f5220844ee0265229ebafb6083704998ca3ebc49800cf52cc",
}
MODES = ("intact", "short", "third", "fourth")


def read(path):
    with path.open(newline="") as src:
        return list(csv.reader(src))


def check_scores(lines):
    # Independent three-step integer recurrence. No C++ state or motor
    # scores are used until the comparison at the end of each calculation.
    a.require(len(lines)==7 and lines[-1]==["payment","0"],"missing fee or scores")
    decoded = []
    for i,r in enumerate(lines[:-1]):
        a.require(len(r)==59,"witness column count")
        v = list(map(int,r))
        a.require(v[:7]==[68407,204139,706,168,7,0,7] and v[9]==i%2,"witness identity")
        a.require(v[7:9]==[[-1,-1],[0,1],[1,2]][i//2],"edge")
        a.require(v[10:13]==[55 if i%2 else 41,47,47],"history")
        x,y,z = v[13:16]
        u,w,t = v[16:19]
        a.require([x,y,z]==[-1,1,0] and [u,w,t]==[[1,0,-1],[0,0,-1],[1,0,0]][i//2],"network")
        h = [0]*3
        for e in v[10:13]:
            h = [max(-1023,min(1023,q)) for q in (x*e, y*e+u*h[0], z*e+w*h[0]+t*h[1])]
        final = [v[43+k]+96*sum(((q>0)-(q<0))*v[19+7*j+k] for j,q in enumerate(h))
                 for k in range(7)]
        a.require(v[40:43]==h and v[50:57]==final,"recomputed state or scores")
        a.require(v[57]==final.index(max(final)) and v[58]==final.count(max(final))==1,"unique winner")
        a.require(v[57]==(5 if i==0 else 0),"choice")
        a.require(v[19:40]+v[43:50]==list(map(int,lines[0][19:40]+lines[0][43:50])),"context changed")
        decoded.append(dict(removed=("none","0 to 1","1 to 2")[i//2],older=v[10],mid=v[11],
                            latest=v[12],state0=h[0],state1=h[1],state2=h[2],
                            rest=final[0],gather=final[5],winner=final.index(max(final))))
    return decoded


def results(directory, previous=None):
    for name,digest in HASH.items():
        a.require(sha256((directory/(name+".raw")).read_bytes()).hexdigest()==digest,"mismatch in "+name)
    rows=read(directory/"world.raw")
    spec=[("source",i) for i in range(1,25)]+[("hard",i) for i in range(1,49)]
    tab=a.validate(SEED,"own32",rows,spec=spec)
    if previous:
        filtered=[r for r in read(previous) if r[:2]==[str(SEED),"own32"] and r[2] in ("source","hard")]
        a.require(rows[:28]==filtered,"historical prefix differs")
    censuses = {57600:tab["source",24], **{57600+i*3600:tab["hard",i] for i in (4,16,48)}}
    seen=set()
    c=Counter()
    for r in read(directory/"census.raw"):
        tick,uid,width,depth,*actions=map(int,r)
        a.require((tick,uid) not in seen and tick in censuses and 0<=depth<=width<=6
                  and len(actions)==16 and min(actions)>=0 and max(actions)<7,"terminal case")
        seen.add((tick,uid))
        correct=all((x==5)==(i%4<2) for i,x in enumerate(actions))
        c[tick,"active"]+=1
        c[tick,"deep"]+=depth>=3
        c[tick,"power"]+=width
        c[tick,"matches"]+=correct
        c[tick,"three"]+=width==3
        c[tick,"three_match"]+=correct and width==3
    summary=[]
    for tick,r in censuses.items():
        a.require(all(c[tick,k]==r[k] for k in ("active","deep","power")),"census differs")
        summary.append(dict(tick=tick, **{k:c[tick,k] for k in
                            ("active","deep","power","matches","three","three_match")},
                            favors=r["favors"],avoids=r["avoids"],probes=r["probes"]))
    return tab,summary,check_scores(read(directory/"decision.raw"))


def maps(directory):
    raw=read(directory/"maps.raw")
    a.require(len(raw)==32*4,"incomplete maps")
    data=[]
    for i,r in enumerate(raw):
        a.require(len(r)==10 and int(r[0])==3780000053+9871*(i//4) and r[1]==MODES[i%4],"map order")
        t,n,b,k,e,l,d,m=map(int,r[2:])
        a.require(1<=t<=14400 and 0<=n<=512 and (not n or t==14400) and
                  0<=k<=b<=d//2 and min(e,l,m)>=0 and t<=d<=512*t and m<=d and
                  (m==0 if r[1]=="intact" else True),"map counts")
        data.append(dict(map_seed=int(r[0]),mode=r[1],ticks=t,active=n,births=b,breeders=k,
                         earned=e,lost=l,decisions=d,altered=m))
    return data


def run_case(directory, direct, all_maps):
    directory.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        exe=run.build(Path(work),direct,HERE/"case.cpp")
        with (directory/"world.raw").open("xb") as f:
            names=[directory/(s+".raw") for s in ("decision","census","maps")]
            subprocess.run([exe,*names],input=b"32\n" if all_maps else b"0\n",stdout=f,check=True)


def report(directory,previous=None,all_maps=False):
    tab,stages,trace=results(directory,previous)
    a.write(directory/"milestones.csv",stages)
    a.write(directory/"choices.csv",trace)
    print("Validated all 72 observation windows, including",sum(v["births"] for v in tab.values()),"births.")
    print("Tick      Alive    Depth >= 3    All 16 cases    Three units")
    for r in stages:
        print(f'{r["tick"]:>7} {r["active"]:>8} {r["deep"]:>13} {r["matches"]:>15} {r["three"]:>14}')
    for r in trace[:2]:
        print("At tick 68407, agent 204139:",r["older"],47,47,
              "gather" if r["winner"]==5 else "rest","with third state",r["state2"])
    print("Removing either connection led to rest on both histories.")
    if all_maps:
        rows=maps(directory)
        a.write(directory/"maps.csv",rows)
        for mode in MODES:
            print(mode,sum(r["active"]>0 for r in rows if r["mode"]==mode),"of 32 futures survived")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--previous",type=Path)
    cli.add_argument("--direct",action="store_true",help="debit inside the serial kernel in a temporary build")
    cli.add_argument("--maps",action="store_true",help="also run 128 alternative futures from tick 57,600")
    args=cli.parse_args()
    print("Selected expensive case. Seed", SEED, "from tick zero. Building the W32 CPU simulator.",flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=args.out or Path(tmp)/"case"
        run_case(path,args.direct,args.maps)
        report(path,args.previous,args.maps)


if __name__=="__main__":
    main()
