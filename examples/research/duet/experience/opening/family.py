"""Descriptive descent of founders and observed UIDs in an intact replay."""
from hashlib import sha256
import struct
from examples.research.duet.experience.opening import long_analysis as obs
from examples.research.duet.experience.upkeep.analyze import require, write

EVENT = struct.Struct("<5Q4H")
ANCHORS = {
    ("source",1):"at2400",("source",2):"at4800",("source",24):"at57600",("hard",4):"at72000",
}


def trace(root,t,ledger,seen,*,events=None):
    """Count living individuals with each UID in their pedigree, including self."""
    labels = {uid:["founder"] for uid in range(1,257)}
    if t["source",1]["births"]:
        labels[257]=["first_birth"]
    for event,v in seen.items():
        labels.setdefault(v["uid"],[]).append(event)
    bits = {uid:1<<i for i,uid in enumerate(labels)}
    targets = {uid:dict(uid=uid,role="|".join(tags),born=0,died=0,parent_a=0,parent_b=0,children=0)
               for uid,tags in labels.items()}
    live = {uid:bits[uid] for uid in range(1,257)}
    with (events or root/"events.bin").open("rb") as src:
        for (key,v),boundary in zip(t.items(),ledger[1:],strict=True):
            block = src.read(int(boundary[2])*EVENT.size)
            require(sha256(block).hexdigest()==boundary[4],"family tape digest")
            for tick,eid,uid,a,b,kind,site,status,reserved in EVENT.iter_unpack(block):
                if kind==1:
                    del live[uid]
                    if uid in targets:
                        targets[uid]["died"]=tick+1
                else:
                    require(kind==2 and uid not in live,"family birth")
                    live[uid]=live[a]|live[b]|bits.get(uid,0)
                    if uid in targets:
                        targets[uid].update(born=tick+1,parent_a=a,parent_b=b)
                    for parent in (a,b):
                        if parent in targets:
                            targets[parent]["children"]+=1
            require(len(live)==v["active"],"family population")
            if key not in ANCHORS:
                continue
            some,all_live = 0,0
            for uid,data in targets.items():
                n = sum(bool(ancestors & bits[uid]) for ancestors in live.values())
                data[ANCHORS[key]]=n
                if uid<=256 and n:
                    some |= bits[uid]
                    if n==len(live):
                        all_live |= bits[uid]
            require(some==obs.mask(v,"u") and all_live==obs.mask(v,"i"),"checkpoint descent")
        require(not src.read(1),"family tape too long")
    write(root/"family.csv",targets.values())
    return targets
