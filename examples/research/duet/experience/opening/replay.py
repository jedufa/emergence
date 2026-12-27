"""Recreate one independent random-policy world from its seed with no forks."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience import from_zero
from examples.research.duet.experience.opening import family, follow as f, long_analysis as obs, run as r
from examples.research.duet.experience.upkeep.analyze import require

EVENT = struct.Struct("<5Q4H")
FILES = ("path.csv","ledger.csv","witness.csv","family.csv")
WITNESS = "event step uid parent_a parent_b width depth action short third recent second older site intake".split()


def read_csv(path,header):
    with path.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==header,"wrong "+path.name+" header")
        return list(reader)


def selected_rows(panel,key,study):
    seed,name = key
    price,level = study.config(name)
    schema = study.HEADER
    indexes = [schema.index("seed"),schema.index("arm"),len(schema)-len(r.STANDARD)]
    wanted = [str(seed),price,str(level)]
    with panel.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==schema,"panel header")
        return [row for row in reader if [row[i] for i in indexes]==wanted
                and row[schema.index("phase")] in ("source","hard")]


def witness(path,t):
    rows = read_csv(path,WITNESS)
    found = {}
    for row in rows:
        kind = row[0]
        v = dict(zip(WITNESS[1:],map(int,row[1:]),strict=True))
        require(kind not in found and 256<v["uid"] and 0<v["parent_a"]<v["parent_b"]<v["uid"]
                and 0<=v["site"]<1024 and 0<=v["depth"]<=v["width"]<=6,"invalid witness")
        if kind in ("unit","deep"):
            require(v["width"]>0 and (kind=="unit" or v["depth"]>=3)
                    and all(v[k]==-1 for k in ("action","short","third","recent","second","older"))
                    and not v["intake"], "birth witness")
        else:
            phase,branch = kind.split("_")
            require(phase in ("source","hard") and branch in ("short","third")
                    and (v["step"]>57600)==(phase=="hard") and (v["step"]-1)%19==7
                    and v["depth"]>=3 and 0<v["step"]<=72000
                    and min(v[k] for k in ("recent","second","older"))>0
                    and all(0<=v[k]<7 for k in ("action","short","third"))
                    and (v["action"]==5 or not v["intake"])
                    and v[branch]!=v["action"],"choice witness")
        found[kind]=v
    for kind in ("unit","deep"):
        require(found.get(kind,{}).get("step",0)==t["hard",4]["first_"+kind],"missing first "+kind)
    for phase in ("source","hard"):
        changes = [v for (p,i),v in t.items() if p==phase and v["switches"]]
        key = phase+"_short"
        require(bool(changes)==(key in found), "missing sampled change")
        if changes:
            require(changes[0]["start"]<found[key]["step"]<=changes[0]["start"]+changes[0]["ticks"],
                    "wrong first sampled window")
    return found


def validate_ledger(path,t):
    rows = read_csv(path,from_zero.COLUMNS)
    require(len(rows)==29, "boundary count")
    previous = 256
    for row,v in zip(rows,[None,*t.values()]):
        done = v["start"]+v["ticks"] if v else 0
        count = 2*v["births"] + previous - v["active"] if v else 0
        previous = v["active"] if v else 256
        require(len(row)==5 and int(row[0])==done and int(row[1])>=265472 and int(row[2])==count
                and all(re.fullmatch("[a-f0-9]{64}",s) for s in row[3:])
                and (count or row[4]==sha256(b"").hexdigest()),"boundary accounting")
    return rows


def ancestry(path,t,ledger,seen):
    # Rebuild the pedigree solely from lifecycle events, independently
    # of the live observer in long.cpp. At death the UID leaves its slot.
    live = {uid:(uid-1,0,0,0,1<<(uid-1),0) for uid in range(1,257)}
    by_slot = {uid-1:uid for uid in live}
    traced = {k:v for k,v in seen.items()}
    with path.open("rb") as src:
        for (_,v),boundary in zip(t.items(),ledger[1:]):
            size = int(boundary[2])*EVENT.size
            data = src.read(size)
            require(len(data)==size and sha256(data).hexdigest()==boundary[4],"event digest")
            born = 0
            previous = (-1,-1)
            for tick,eid,uid,a,b,kind,site,status,reserved in EVENT.iter_unpack(data):
                slot = eid & ((1<<48)-1)
                require(v["start"]<=tick<v["start"]+v["ticks"] and kind in (1,2)
                        and 0<=site<1024 and (tick,eid)>previous and eid>>48==kind and slot<512
                        and status==1 and not reserved,"invalid lifecycle event")
                previous = tick,eid
                if kind==1:
                    require(by_slot.pop(slot)==uid and live.pop(uid)[:3]==(slot,a,b),"invalid death")
                else:
                    require(slot not in by_slot and uid not in live and a<b<uid and
                            live[a][3]<=tick and live[b][3]<=tick,"invalid parents")
                    by_slot[slot]=uid
                    live[uid]=(slot,a,b,tick+1,live[a][4]|live[b][4],max(live[a][5],live[b][5])+1)
                    born += 1
                    for k,u in list(traced.items()):
                        if uid!=u["uid"]:
                            continue
                        require((a,b)==(u["parent_a"],u["parent_b"]),"witness parents")
                        if k in ("unit","deep"):
                            require((tick+1,site)==(u["step"],u["site"]),"witness birth")
                        else:
                            require(tick+1<u["step"],"choice before birth")
                        del traced[k]
            union,common,high = 0,(1<<256)-1 if live else 0,0
            for slot,a,b,step,bits,height in live.values():
                union |= bits
                common &= bits
                high = max(high,height)
            require(len(live)==v["active"] and born==v["births"] and high==v["height"]
                    and union==obs.mask(v,"u") and common==obs.mask(v,"i"),"independent pedigree")
        require(not traced and not src.read(1),"missing witness UID or trailing events")


def fingerprint(out,key):
    return dict(seed=key[0],name=key[1],
                files={name:sha256((out/name).read_bytes()).hexdigest() for name in FILES})


def manifest(study,shared=False):
    if shared:
        return r.HERE/"shared.json"
    return r.HERE/("selected.json" if study is f else "local_selected.json")


def run(out,key,*,study=f,alternate=False,keep=False):
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        exe = study.build(Path(work),alternate)
        rows,offsets = study.one(exe,key,out,solo=True)
    t = obs.validate(*key,rows,solo=True,study=study)
    (out/"prefix.raw").unlink()
    with (out/"path.csv").open("x",newline="") as dest:
        writer = csv.writer(dest,lineterminator="\n")
        writer.writerow(study.HEADER)
        writer.writerows(rows)
    born = 0
    decoded = []
    for v in t.values():
        born += v["births"]
        decoded.append(dict(v,born=born))
    from_zero.ledger(out,offsets,decoded)
    seen = witness(out/"witness.csv",t)
    ledger = validate_ledger(out/"ledger.csv",t)
    ancestry(out/"events.bin",t,ledger,seen)
    family.trace(out,t,ledger,seen)
    if not keep:
        for name in ("states.bin","events.bin"):
            (out/name).unlink()
    return t,seen


def verify(root,key,*,study=f,shared=False):
    saved = json.loads(manifest(study,shared).read_text())
    target = selected_rows(root/"panel.csv",key,study)
    for build in ("solo","alternate"):
        out = (root/"shared" if shared else root)/build
        require(fingerprint(out,key)==saved,"replay fingerprint")
        rows = read_csv(out/"path.csv",study.HEADER)
        require(rows==target,"intact replay differs from panel")
        t = obs.validate(*key,rows,solo=True,study=study)
        witness(out/"witness.csv",t)
        validate_ledger(out/"ledger.csv",t)


def replay(out,*,study=f,alternate=False,keep=False,shared=False):
    target = json.loads(manifest(study,shared).read_text())
    key = target["seed"],target["name"]
    print("Replaying one outcome-selected history from empty added loci and random policies.")
    print("Origin",*key,flush=True)
    t,seen = run(out,key,study=study,alternate=alternate,keep=keep)
    require(fingerprint(out,key)==target,"replay differs from published record")
    for event,v in seen.items():
        print(f"Step {v['step']:>6,}    {event:<13} UID {v['uid']}")
    print("\n  End step     Alive   Births to date   Deep now    Founder IDs in pedigree")
    births = 0
    for v in t.values():
        births += v["births"]
        print(f"{v['start']+v['ticks']:10,} {v['active']:9} {births:16,} {v['deep']:10} {v['any']:26}")
    print("Verified 28 measurements, 29 state and event records, choice witnesses and ancestry.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,help="new directory for the four records")
    cli.add_argument("--tapes",action="store_true",help="also retain binary tapes with --out")
    cli.add_argument("--alternate",action="store_true",help="use separately coded eligibility")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--shared",action="store_true",help="first S2400 survivor in panel order")
    source.add_argument("--local",action="store_true",help="replay the constant local rule experiment")
    args = cli.parse_args()
    if args.local:
        from examples.research.duet.experience.opening import local as study
    else:
        study = f
    if args.out:
        replay(args.out,study=study,alternate=args.alternate,shared=args.shared,keep=args.tapes)
    elif args.tapes:
        cli.error("--tapes needs --out")
    else:
        with tempfile.TemporaryDirectory() as work:
            replay(Path(work)/"history",study=study,alternate=args.alternate,shared=args.shared)
