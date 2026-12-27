"""One continuous W32 memory episode. Only Python's standard library and g++."""
import argparse
import csv
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
MEMORY=HERE.parent/"memory"
STAGES=tuple([f"source{i}" for i in range(1,25)]+[f"hard{i}" for i in range(1,5)])
HEADER=("seed background units stage connected carry opposing motor alive births breeders mutations ticks "
        "decisions risk gathers risky good bad earned lost first checked pairs visible up down both "
        "neither steady changed altered matched prefer avoid stable absent coded inexact").split()
FIRSTS=("first tick agent child site receiver direct link delayed margin "
        "before after prior_intake actual repeated intake").split()
LEDGER="stage elapsed alive births deaths state_sha256 circuits_sha256 events_sha256".split()


def build(path,alternate=False):
    """Call the observer only after the tick and all its births are complete."""
    src=(MEMORY/"cell.hpp").read_text()
    anchor="        }\n        assert(q.first==z.m.breeders"
    if src.count(anchor)!=1:
        raise ValueError("the simulation loop has changed")
    observer="            z.after(tick,id,site,old,actions,intake);\n"
    (path/"cell.hpp").write_text(src.replace(anchor,observer+anchor))
    (path/"acquisition.hpp").write_bytes((MEMORY/"acquisition.hpp").read_bytes())
    exe=path/("alternate" if alternate else "standard")
    flags=["-O2","-ftrivial-auto-var-init=pattern"] if alternate else ["-O3"]
    subprocess.run(["g++","-std=c++20","-fno-strict-aliasing","-DDUET_UNITS=2",*flags,
                    "-I",path,"-I",MEMORY,HERE/"episode.cpp","-o",exe],check=True)
    return exe

EVENT=struct.Struct("<5Q4H")
CHECKS="origin seed windows_sha256 tape_sha256 ledger_sha256 firsts_sha256".split()
ACTIONS="rest north east south west gather attack".split()


def digest(block):
    return hashlib.sha256(block).hexdigest()


def origins(path=HERE/"origins.csv"):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=CHECKS[:3]:
            raise ValueError("unrecognized origin table")
        keys=[(int(seed),sha) for i,seed,sha in reader if int(i)==reader.line_num-2]
    if len(keys)!=96 or len({v for v,_ in keys})!=96:
        raise ValueError("incomplete or duplicated origins")
    return keys


def block(rows):
    return "".join(",".join(map(str,row))+"\n" for row in rows).encode("ascii")


def validate(rows,seed):
    if len(rows)!=28:
        raise ValueError("incomplete replay")
    start=256
    for stage,row in zip(STAGES,rows):
        if row[:4]!=[str(seed),"144","2",stage]:
            raise ValueError("episode identity mismatch")
        x=dict(zip(HEADER[4:],map(int,row[4:]),strict=True))
        steps=2400 if stage.startswith("source") else 3600
        if (min(x.values())<0 or x["ticks"]>steps or x["alive"] and x["ticks"]!=steps
                or bool(start)!=bool(x["ticks"]) or x["first"]!=x["breeders"]
                or x["steady"]+x["changed"]!=x["decisions"]+x["alive"]-start-x["births"]
                or not x["motor"]<=x["opposing"]<=x["carry"]<=x["connected"]<=x["alive"]<=512):
            raise ValueError(f"inconsistent stage {stage}")
        start=x["alive"]


def check_events(data,slots,live,begin,end,next_id):
    """Reconstruct the native population independently from every event."""
    last=(-1,-1)
    for tick,event,uid,a,b,kind,site,status,reserved in EVENT.iter_unpack(data):
        j=event&((1<<48)-1)
        if (kind not in (1,2) or kind!=event>>48 or j>=512 or status!=1 or reserved or site>=1024
                or not begin<=tick<end or (tick,event)<=last):
            raise ValueError("malformed or out-of-order event")
        last=tick,event
        if kind==1:
            if slots[j]!=uid or uid not in live:
                raise ValueError("death of missing agent")
            slots[j]=0
            live.remove(uid)
        else:
            if slots[j] or uid!=next_id or a>=b or a not in live or b not in live:
                raise ValueError("invalid birth or parent")
            slots[j]=uid
            live.add(uid)
            next_id+=1
    return next_id


def ledger(rows,path):
    elapsed=0
    slots=list(range(1,257))+[0]*256
    live=set(range(1,257))
    next_id=257
    result=[]
    tape=hashlib.sha256()
    with path.open("rb") as f:
        def take(n):
            data=f.read(n)
            if len(data)!=n:
                raise ValueError("truncated replay tape")
            tape.update(data)
            return data
        stamps=take(4*1024)
        if max(struct.unpack("<1024I",stamps))>=8:
            raise ValueError("invalid site offsets")
        for r in [None,*rows]:
            stage=r[3] if r else "start"
            alive,births,steps=(int(r[8]),int(r[9]),int(r[12])) if r else (256,0,0)
            deaths=len(live)+births-alive
            if deaths<0:
                raise ValueError("negative deaths")
            events=take(EVENT.size*(deaths+births))
            next_id=check_events(events,slots,live,elapsed,elapsed+steps,next_id)
            elapsed+=steps
            state=take(265472)
            circuits=take(512*54)
            header=struct.unpack_from("<24Q",state)
            ids=struct.unpack_from("<512Q",state,32000)
            bits=int.from_bytes(state[31936:32000],"little")
            if (header[1:5]!=(elapsed,next_id,alive,0) or header[15]!=next_id-257
                    or header[16]!=next_id-1-alive or len(live)!=alive
                    or any(slots[j]!=(uid if bits>>j&1 else 0) for j,uid in enumerate(ids))):
                raise ValueError(f"events disagree with native state at {stage}")
            if r is None and (any(circuits) or struct.unpack_from("<256h",state,24768)!=(30,)*256):
                raise ValueError("nonblank circuits or initial energy mismatch")
            result.append([stage,elapsed,alive,births,deaths,digest(stamps+state),
                           digest(circuits),digest(events)])
        if f.read(1):
            raise ValueError("trailing bytes in replay tape")
    return result,tape.hexdigest()


def check_firsts(firsts,elapsed):
    seen=set()
    for r in firsts:
        name=r[0]
        if (len(r)!=len(FIRSTS) or name in seen or name not in
                {"birth","mutation","delta","oriented","parent","source_choice","hard_choice"}
                or not 0<=int(r[1])<elapsed):
            raise ValueError("invalid milestone")
        seen.add(name)
        if name not in {"birth","mutation"}:
            i,x,link,y,margin=map(int,r[5:10])
            if i not in (0,1) or abs(x)!=1 or x!=-link*y or (name=="oriented" and margin<=0):
                raise ValueError("inconsistent signed comparison")
        if name.endswith("_choice"):
            before,after,amount,actual,repeated,intake=map(int,r[10:])
            if (before+amount-1!=after or abs(amount)<=1 or min(before,after)<1
                    or max(before,after)>1023 or (actual==5)==(repeated==5)
                    or actual not in range(7) or repeated not in range(7)
                    or (intake and actual!=5)
                    or name=="hard_choice" and int(r[1])<57602
                    or name=="source_choice" and int(r[1])>=57600):
                raise ValueError("inconsistent action replay")


def episode(exe,i,key,tape):
    seed,sha=key
    text=subprocess.check_output([exe,tape],input=f"{seed}\n".encode())
    lines=list(csv.reader(text.decode("ascii").splitlines()))
    rows=[r for r in lines if r[0]!="@"]
    firsts=[r[1:] for r in lines if r[0]=="@"]
    validate(rows,seed)
    if digest(block(rows))!=sha or block(rows)!=b''.join(
            line for line in text.splitlines(keepends=True) if not line.startswith(b'@,')):
        raise ValueError(f"origin {i} does not match the published 28 windows")
    boundaries,tape_hash=ledger(rows,tape)
    check_firsts(firsts,boundaries[-1][1])
    return rows,firsts,boundaries,[i,seed,sha,tape_hash,digest(block(boundaries)),digest(block(firsts))]


def save(directory,results):
    directory.mkdir()
    windows,firsts,ledgers,checks=zip(*results)
    for name,header,groups in (("windows",HEADER,windows),("firsts",FIRSTS,firsts),
                               ("ledger",LEDGER,ledgers)):
        tagged=name!="windows"
        with (directory/f"{name}.csv").open("xb") as f:
            f.write(block([["origin","seed",*header] if tagged else header]))
            for info,rows in zip(checks,groups):
                f.write(block([[*info[:2],*r] for r in rows] if tagged else rows))
    (directory/"checks.csv").write_bytes(block([CHECKS,*checks]))


def describe(result):
    rows,firsts,boundaries,(i,seed,_,tape_hash,_,_)=result
    print(f"One world from 256 founders, origin {i}, seed {seed}")
    print("Each starts with 30 energy and a blank two-unit circuit. Mating requires 60.")
    print("Every child receives 30. Each parent pays 15. Both mutation systems stay on.")
    print("Risk rises from 144 to 384 per 1,024 at tick 57,600. No transfer or restart.")
    print("\nFirst events, with zero-based tick numbers")
    labels={"birth":"child","mutation":"child with a circuit mutation",
            "delta":"child with a comparison","oriented":"child with a gather-favoring comparison",
            "parent":"comparison carrier to reproduce"}
    for m in sorted(firsts,key=lambda row:int(row[1])):
        name,tick,agent=m[:3]
        prefix=f"  {int(tick):>6,}  "
        if name in labels:
            print(prefix+f"First {labels[name]} was agent {agent}.")
        else:
            a,b,n,actual,same,intake=map(int,m[10:])
            print(prefix+f"Agent {agent} went from {a} to {b} on a harvest of {n:+d}.")
            print("          "+f"Next choice was {ACTIONS[actual]} (intake {intake:+d}). "
                  f"Repeating {b} would give {ACTIONS[same]}.")
    print("Only the factual action enters the world. The alternative is a one-decision replay.")
    print("A gather-favoring comparison adds to gather over rest after a gain. Other scores still matter.")
    print("\n             Ticks run    Alive   Comparisons    Births    Breeders")
    for row,h in zip(rows,boundaries[1:]):
        if row[3] in ("source1","source6","source12","source18","source24",*STAGES[-4:]):
            print(f"{row[3]:<10}{h[1]:>12,}{h[2]:>9,}{int(row[6]):>14,}"
                  f"{int(row[9]):>10,}{int(row[10]):>12,}")
    print("Births and breeders cover each displayed window only.")
    print("A breeder is born and becomes a parent within that window.")
    end=boundaries[-1]
    if end[2]:
        print(f"At tick 72,000 the population still had {end[2]} living agents.")
    else:
        print(f"The population went extinct after {end[1]:,} ticks. Later rows have no activity.")
    print("All 28 windows agree with the archived fingerprint.")
    print("New binary trace SHA-256",tape_hash)


def reference(check,path=HERE/"proofs.csv"):
    """When published, compare against this audit's additional per-world digests."""
    if not path.exists():
        return False
    with path.open() as f:
        rows=list(csv.reader(f))
    if (len(rows)!=97 or rows[0]!=CHECKS or rows[int(check[0])+1]!=list(map(str,check))):
        raise ValueError(f"new replay digests differ at origin {check[0]}")
    return True


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--origin",type=int,choices=range(96),metavar="0..95",default=1)
    cli.add_argument("--trace",type=Path,help="new folder for CSVs and full binary tape")
    cli.add_argument("--verify",action="store_true",help="also replay in another process and build")
    args=cli.parse_args()
    i=args.origin
    key=origins()[i]
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)
        print(f"Building the CPU simulation and replaying origin {i}...",flush=True)
        result=episode(build(path),i,key,path/"episode.bin")
        if args.verify:
            again=episode(build(path,True),i,key,path/"again.bin")
            if again!=result:
                raise ValueError("alternate build differs")
            print("The two builds agree on all windows, milestones and binary digests.")
        verified=reference(result[-1])
        describe(result)
        if verified:
            print("The states, circuits, event stream and milestones match the replay audit.")
        else:
            print("Additional chronicle digests unavailable. Only the historical rows were pinned.")
        if args.trace:
            import shutil
            save(args.trace,[result])
            shutil.copyfile(path/"episode.bin",args.trace/"episode.bin")
            print("Trace saved in",args.trace)


if __name__=="__main__":
    main()
