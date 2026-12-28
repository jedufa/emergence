"""Measure the target reading's motor contrasts on verified individual entry histories."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[7]))
from examples.research.duet.experience.duplication.delay.matched.balance import audit as balance
from examples.research.duet.experience.duplication.delay.matched.readings import audit as readings, cells

run, check = readings.run, readings.check
DATA = HERE/"data"
COUNTS = ("active","old_enough","unequal","responsive","flat_responsive","usual","flat","both","same")
HEADER = ("group","seed",*COUNTS,"agents_sha256")
GROUPS = ("lost","focal","other","earlier","balance")
SCOPE = ("Exploratory. Same agents and stored histories at challenge entry. Counts refer to relative "
         "action scores, not winning actions or survival. Selected histories only. The groups use known outcomes.")


def motors(genes):
    """The seven output coefficients are strand sums. Only inputs and links use signs."""
    def value(k):
        return sum(g[k] for g in genes if k < len(g))
    size = cells.ADDRESSES.index(max(map(len,genes)))
    return tuple(tuple(value(base+2+a) for a in range(7)) for base in cells.ADDRESSES[:size])


def contrast(weights, states):
    """Six action differences relative to action zero, per unit of gain."""
    return tuple(sum(((v>0)-(v<0))*(w[k]-w[0]) for w,v in zip(weights,states,strict=True))
                 for k in range(1,7))


def evaluate(genes, clocks, history, actual, intake, enabled):
    target, channel = (3,1) if intake else (4,0)
    weights = motors(genes)
    impulse = [(0,0)]*(target-1) + [(1-channel,channel)]
    eligible = len(history)>=target
    differs = eligible and history[target-1][channel]!=history[0][channel]
    changed = list(history)
    if differs:
        pair = list(changed[target-1])
        pair[channel] = history[0][channel]
        changed[target-1] = tuple(pair)

    def evaluate_mode(delay, factual=None):
        def replay(values):
            return cells.reconstruct(genes,clocks,values,intake,delay)[0]
        response = replay(impulse)
        responsive = any(x!=0 and len(set(w))>1 for w,x in zip(weights,response,strict=True))
        if not differs:
            return responsive, (0,)*6
        before = contrast(weights, factual if factual is not None else replay(history))
        after = contrast(weights,replay(changed))
        return responsive, tuple(b-a for a,b in zip(before,after,strict=True))

    normal, usual = evaluate_mode(enabled,actual)
    no_delay, flat = evaluate_mode(False) if enabled else (normal,usual)
    hits = any(usual), any(flat)
    flags = (True,eligible,differs,normal,no_delay,*hits,all(hits),all(hits) and usual==flat)
    return tuple(map(int,flags)), usual, flat


def category(p):
    if p["sensor"]=="energy":
        return "balance"
    if p["seed"]==run.EARLIER:
        return "earlier"
    if p["seed"] in run.FOCAL:
        return "focal"
    if (p["normal_active"] and p["novel_active"] and not p["flat_active"] and not p["novelflat_active"]):
        return "lost"
    return "other"


def measure(folder, parent, *, fresh=False):
    def read(name, which):
        data = (folder/name).read_bytes()
        check(sha256(data).hexdigest()==parent[which+"_sha256"], "snapshot changed")
        return data
    state = read("frame.entry","entry")
    memory = read("frame.memory","memory")
    entry = cells.split(memory, [parent["active"]]+[parent[b+"_active"] for b in run.a.BRANCHES])[0]
    intake, enabled = parent["sensor"]=="intake", parent["arm"]=="delay"
    totals = [0]*len(COUNTS)
    digest = sha256()

    def observe(agent, genes, clocks, history, actual):
        flags, usual, flat = evaluate(genes,clocks,history,actual,intake,enabled)
        for i,v in enumerate(flags):
            totals[i] += v
        digest.update((",".join(map(str, (agent,*flags,*usual,*flat)))+"\n").encode("ascii"))

    width = cells.verify(state,entry,tick=parent["ticks"],active=parent["active"],births=parent["births"],
                         intake=intake,enabled=enabled,observe=observe)
    check(width==parent["width"], "entry width")
    result = dict(group="signal" if fresh else category(parent),seed=parent["seed"],**dict(zip(COUNTS,totals,strict=True)),
                  agents_sha256=digest.hexdigest())
    validate(result,parent,fresh=fresh)
    return result


def validate(row, p, *, fresh=False):
    check(row["group"]==("signal" if fresh else category(p)) and row["seed"]==p["seed"], "entry identity")
    n,old,diff,normal,instant,u,f,both,same = (row[k] for k in COUNTS)
    check(n==p["active"] and normal==p["responsive"], "native census disagreement")
    check(0<=normal<=n and 0<=instant<=n and 0<=diff<=old<=n, "invalid exposure")
    check(0<=same<=both<=min(u,f) and u+f-both<=diff, "invalid overlap")
    if p["arm"]=="sham":
        check(normal==instant and u==f==both==same, "sham timing changed scores")
    text = row["agents_sha256"]
    check(len(text)==64 and all(c in '0123456789abcdef' for c in text), "invalid digest")
    check((n==0)==(text==sha256(b"").hexdigest()), "empty agent commitment disagrees with census")


def parents():
    readings.verify()
    balance.verify()
    return run.cases()+balance.study.parents()


def summary(rows):
    groups = {}
    for key in GROUPS:
        selected = [r for r in rows if r["group"]==key]
        groups[key] = dict(histories=len(selected), **{k:sum(r[k] for r in selected) for k in COUNTS},
                           with_both=sum(r["both"]>0 for r in selected))
    check([g["histories"] for g in groups.values()]==[16,5,6,1,3], "group size")
    return dict(schema="duet.delay.entry-contrasts.v1", histories=len(rows), groups=groups,
                table_sha256=sha256(run.table(rows,HEADER)).hexdigest(), scope=SCOPE)


def verify(folder=DATA):
    folder = Path(folder)
    data = (folder/"entries.csv").read_bytes()
    rows = []
    for r,p in zip(csv.DictReader(data.decode("ascii").splitlines(),strict=True),parents(),strict=True):
        check(tuple(r)==HEADER and None not in r.values(), "invalid entry row")
        for key in ("seed",*COUNTS):
            r[key] = int(r[key])
        validate(r,p)
        rows.append(r)
    check(run.table(rows,HEADER)==data, "noncanonical table")
    result = summary(rows)
    check((folder/"summary.json").read_bytes()==run.encoded(result), "summary drift")
    return result, rows


def replay(readings_root,balance_root,dest):
    dest = dest.resolve()
    check(not dest.is_relative_to(run.study.ROOT), "use a fresh private destination")
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    for module,root in ((readings,readings_root),(balance,balance_root)):
        check(module.verify(root)==module.verify(), "public input mismatch")
    rows = []
    for p in parents():
        root = readings_root if p["sensor"]=="intake" else balance_root
        main, alt = [measure(root/("work-"+label)/str(p["seed"]),p) for label in ("main","alt")]
        check(main==alt,"alternate disagreement")
        rows.append(main)
    run.native.save(dest/"entries.csv",run.table(rows,HEADER))
    run.native.save(dest/"summary.json",run.encoded(summary(rows)))
    return verify(dest)[0]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay",type=Path,nargs=3,metavar=("READINGS","BALANCE","DEST"))
    args = cli.parse_args()
    result = replay(*args.replay) if args.replay else verify()[0]
    print(json.dumps(result,sort_keys=True,separators=(",",":")))
