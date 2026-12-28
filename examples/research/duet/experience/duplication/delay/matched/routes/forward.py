"""Cross-check entry contrasts by shifting physical queues forward over retained observations.

Requires private replay directories. This decoder imports no experiment code,
reconstructs from rest, and compares counts and per-agent commitments.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
COUNTS = ("active", "old_enough", "unequal", "responsive", "flat_responsive", "usual", "flat", "both", "same")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def rows(path):
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        result = list(reader)
        check(len(set(reader.fieldnames or ()))==len(reader.fieldnames or ()) and
              all(None not in r and None not in r.values() for r in result), "malformed "+path.name)
        return result


def take(stream, fmt):
    fmt = "<"+fmt
    data = stream.read(struct.calcsize(fmt))
    check(len(data)==struct.calcsize(fmt), "truncated record")
    return struct.unpack(fmt, data)


def sign(x):
    return int(x>0)-int(x<0)


def decode(state, memory, agent, harvest):
    sizes, genes = [], []
    for _ in range(2):
        n, = take(state, "i")
        check(0<=n<=6, "strand size")
        sizes.append(n)
        length = n*(n+9)
        genes.append(take(state, f"{length}b")+(0,)*(90-length))
    take(state, "4i")  # two silent pairs
    width = max(sizes)
    hidden = take(state, f"{width}i")
    age, = take(state, "i")
    check(0<=age<=57600 and take(memory, "Qi")==(agent,age), "entry record identity")
    energy = take(state, f"{min(age,6)}i")
    amounts = [take(state, "ii")[1] for _ in range(min(age,2))]
    recent = [take(memory, "ii") for _ in range(min(age,18))]
    check(list(energy)==[x for x,_ in recent[:6]], "balance history")
    check(amounts==[y for _,y in recent[:2]] if harvest else all(y==0 for _,y in recent), "second input")
    clocks = [take(memory, "90B") for _ in range(2)]
    check(max(map(max,clocks))<=2, "queue delay")
    queues = take(memory, "180i")
    sums = [a+b for a,b in zip(*genes)]
    links, outputs = [], []
    for i in range(width):
        base = i*(i+9)
        outputs.append(sums[base+2:base+9])
        sources = [(base,-2)]  # balance and harvest follow all hidden cells
        if harvest:
            sources.append((base+1,-1))
        sources.extend((base+9+2*j,j) for j in range(i))
        for site, src in sources:
            weight = sign(sums[site])
            if weight:
                delay = max(clocks[k][site] for k in (0,1) if weight*genes[k][site]>0)
                links.append((i,src,weight,delay,2*site))
    return list(reversed(recent)), hidden, queues, links, outputs


def forward(history, links, width, enabled):
    """All row links read the previous update. A sham still fills its physical queues."""
    state = [0]*width
    queues = [0]*180
    for balance, harvest in history:
        inputs = state+[balance,harvest]
        values = [0]*width
        for i,j,weight,d,ptr in links:
            value = inputs[j]
            if d:
                older = queues[ptr+d-1]
                if d==2:
                    queues[ptr+1] = queues[ptr]
                queues[ptr] = value
                if enabled:
                    value = older
            values[i] += weight*value
        state = [max(-1023,min(1023,v)) for v in values]
    return tuple(state), tuple(queues)


def scores(state, outputs):
    # Per unit of gain. Subtract the entire action-zero score after summing the rows.
    raw = [sum(sign(v)*w[k] for v,w in zip(state,outputs,strict=True)) for k in range(7)]
    return [v-raw[0] for v in raw[1:]]


def probe(record, harvest, enabled):
    history, stored, queues, links, outputs = record
    lag, channel = (3,1) if harvest else (4,0)
    eligible = len(history)>=lag
    edited = list(history)
    if eligible:
        x, y = history[-lag]
        edited[-lag] = (x,history[-1][1]) if harvest else (history[-1][0],y)
    impulse = [(1-channel,channel)]+[(0,0)]*(lag-1)

    def evaluate(timed):
        response, _ = forward(impulse,links,len(outputs),timed)
        reachable = any(v and max(w)>min(w) for v,w in zip(response,outputs,strict=True))
        before, pending = forward(history,links,len(outputs),timed)
        if timed==enabled:
            check(before==stored and pending==queues, "factual hidden cells or queued values")
        after, _ = forward(edited,links,len(outputs),timed)
        return reachable, tuple(a-b for a,b in zip(scores(after,outputs),scores(before,outputs),strict=True))

    normal, usual = evaluate(enabled)
    simple, flat = evaluate(False) if enabled else (normal,usual)
    joint = any(usual) and any(flat)
    flags = (1,eligible,history!=edited,normal,simple,any(usual),any(flat),joint,joint and usual==flat)
    return tuple(map(int, flags)), usual, flat


def verify_one(root, row, harvest, enabled, parent=None):
    seed = int(row["seed"])

    def load(name):
        main, alt = [(root/("work-"+m)/str(seed)/("frame."+name)).read_bytes() for m in ("main","alt")]
        check(main==alt, f"{seed} {name} differs between builds")
        if parent is not None:
            check(sha256(main).hexdigest()==parent[name+"_sha256"], f"{seed} {name} differs from archive")
        return main

    data = load("entry")
    state, memory = BytesIO(data[265472:]), BytesIO(load("memory"))
    header = struct.unpack_from("<18Q",data)
    alive = struct.unpack_from("<16I",data,31936)
    ids = struct.unpack_from("<512Q",data,32000)
    slots = [j for j in range(512) if alive[j//32] & (1<<(j%32))]
    check(header[1]==57600 and len(slots)==header[3] and header[15]+256==header[3]+header[16], "entry census")
    digest = sha256()
    counts = [0]*len(COUNTS)
    for slot in slots:
        uid = ids[slot]
        flags, usual, flat = probe(decode(state,memory,uid,harvest),harvest,enabled)
        counts = [x+y for x,y in zip(counts,flags,strict=True)]
        digest.update((",".join(map(str,(uid,*flags,*usual,*flat)))+"\n").encode("ascii"))
    # Only the entry prefix of frame.memory is used. Challenge records follow it.
    check(not state.read(), "unused entry bytes")
    for k, v in zip(COUNTS,counts,strict=True):
        check(str(v)==row[k], f"{seed} {k} differs")
    check(digest.hexdigest()==row["agents_sha256"], f"{seed} per-agent commitment differs")
    return len(slots)


def check_signal(root):
    forecast = rows(root/"forecast.csv")
    seeds = [1707100171+11801*i for i in range(128)]
    check([int(r["seed"]) for r in forecast]==seeds, "forecast assignment")
    # The forecast can be checked before the signal archive is published.
    # Bind to the archived input hashes too whenever they are available.
    source = HERE.parent/"signal/data/intake-main.csv"
    parents = rows(source) if source.exists() else [None]*len(seeds)
    live, agents = set(), 0
    for row, parent in zip(forecast,parents,strict=True):
        check(row["group"]=="signal", "forecast group")
        if parent is not None:
            check((row["seed"],row["active"])==(parent["seed"],parent["active"]), "forecast identity")
        n = int(row["active"])
        for rule,k in (("equal_rule","same"), ("both_rule","both")):
            check(row[rule]==(str(int(20*int(row[k])>=n)) if n else ""), "forecast threshold")
        if not n:
            check(all(row[k]=="0" for k in COUNTS) and row["agents_sha256"]==sha256(b"").hexdigest(),
                  "nonempty early loss")
            continue
        live.add(row["seed"])
        agents += verify_one(root,row,True,True,parent)
    for mode in ("main","alt"):
        actual = {p.parent.name for p in (root/("work-"+mode)).glob("*/frame.entry")}
        check(actual==live, "forecast snapshot coverage")
    return dict(signal_entries=len(live), signal_agents=agents)


def verify(readings, balance, signal=None):
    expected = rows(HERE/"data/entries.csv")
    harvest = rows(HERE.parent/"readings/data/source-main.csv")
    cases = json.loads((HERE.parent/"balance/data/summary.json").read_bytes())["cases"]
    check(len(harvest)==28 and len(cases)==3, "case coverage")
    agents = 0
    for record, parent in zip(expected[:28],harvest,strict=True):
        group = "other"
        if parent["seed"]=="1647796272":
            group = "earlier"
        elif int(parent["normal_active"]) and int(parent["novel_active"]):
            flags = [int(parent[k])>0 for k in ("flat_active","novelflat_active")]
            group = "focal" if all(flags) else "other" if any(flags) else "lost"
        check(record["seed"]==parent["seed"] and record["group"]==group, "harvest assignment")
        agents += verify_one(readings,record,True,True,parent)
    for record, case in zip(expected[28:],cases,strict=True):
        check(int(record["seed"])==case["seed"] and record["group"]=="balance", "balance assignment")
        folder = "data" if case["seed"]==1647111814 else "energy"
        parent, = [r for r in rows(HERE.parents[1]/folder/"main.csv") if r["seed"]==record["seed"]
                   and r["period"]=="3" and r["sensor"]=="energy" and r["arm"]==case["arm"]]
        agents += verify_one(balance,record,False,case["arm"]=="delay",parent)
    result = dict(entries=len(expected), agents=agents)
    if signal is not None:
        result.update(check_signal(signal))
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("readings", type=Path)
    cli.add_argument("balance", type=Path)
    cli.add_argument("--signal", type=Path, help="directory with forecast.csv and replay snapshots")
    args = cli.parse_args()
    print(json.dumps(verify(args.readings,args.balance,args.signal), sort_keys=True))
