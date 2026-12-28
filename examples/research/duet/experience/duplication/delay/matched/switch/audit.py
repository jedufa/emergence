"""Verify the seven branches per parent and describe each field separately."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.duplication.delay.matched.switch import run

a, check = run.a, run.check
DATA = HERE/"data"
OUTCOME = (*a.MEASURES,"state_sha256","memory_sha256")
EMPTY = sha256(b"").hexdigest()


def validate(row, parent, branch, group):
    n,t,d,b,p,e,s,altered = (row[k] for k in a.MEASURES)
    check(all(type(row[k])==int and row[k]>=0 for k in a.MEASURES), "negative or invalid counter")
    check(0<t<=14400 and parent["active"]+t-1<=d<=512*t and n<=min(512,parent["active"]+b)
          and (not n or t==14400), "invalid challenge exposure")
    check(b<=d and p<=min(d,e+s) and e<=6*d and s<=9*e and altered<=d, "invalid bill or outcomes")
    for k in ("state_sha256","memory_sha256"):
        check(re.fullmatch(r"[a-f0-9]{64}",row[k]),"invalid digest")
    check((row["memory_sha256"]==EMPTY)==(n==0) and row["state_sha256"]!=EMPTY, "empty state or memory")
    if branch in a.BRANCHES:
        check(all(row[k]==parent[branch+"_"+k] for k in a.MEASURES)
              and row["state_sha256"]==parent[branch+"_sha256"], "parent challenge drift")
        if not altered and branch in ("cut","flat","novelflat"):
            intact = group["novel" if branch=="novelflat" else "normal"]
            check(all(row[k]==intact[k] for k in OUTCOME), "changed memory in unchanged challenge")
    else:
        check(not altered, "unexpected score intervention")


def read(path, parents):
    rows = []
    with path.open(encoding="ascii",newline="") as stream:
        reader = csv.DictReader(stream,strict=True)
        check(tuple(reader.fieldnames or ())==run.HEADER,"incorrect header")
        for arm,parent in parents:
            group = {}
            for branch in (*a.BRANCHES,"switch","novelswitch"):
                row = next(reader,None)
                check(row and None not in row and None not in row.values(),"incomplete row")
                for k in ("idx","seed","field",*a.MEASURES):
                    row[k] = int(row[k])
                field = parent["field" if branch.startswith("novel") else "seed"]
                challenge = ("silent" if arm=="intake" else "intake") if branch.endswith("switch") else arm
                expected = parent["idx"],parent["seed"],field,arm,challenge,branch
                check(tuple(row[k] for k in run.HEADER[:6])==expected, "incorrect assignment or ordering")
                validate(row,parent,branch,group)
                group[branch] = row
                rows.append(row)
        check(next(reader,None) is None,"extra branch")
    check(path.read_bytes()==run.table(rows,run.HEADER),"noncanonical table")
    return rows


def summarize(rows):
    outcomes = {(r["seed"],r["development"],r["branch"]):r for r in rows}
    groups = {}
    for arm in run.base.ARMS:
        seeds = [r["seed"] for r in rows if r["branch"]=="normal" and r["development"]==arm]
        check(len(set(seeds))==len(seeds)==8,"wrong founder count")
        groups[arm] = {}
        for field,before,after in (("original","normal","switch"),("alternate","novel","novelswitch")):
            left = [outcomes[s,arm,before] for s in seeds]
            right = [outcomes[s,arm,after] for s in seeds]
            pairs = [(x["active"]>0,y["active"]>0) for x,y in zip(left,right,strict=True)]
            groups[arm][field] = dict(
                unchanged_survival=sum(x for x,y in pairs),switched_survival=sum(y for x,y in pairs),
                losses=[s for s,p in zip(seeds,pairs) if p==(True,False)],
                rescues=[s for s,p in zip(seeds,pairs) if p==(False,True)],
                unchanged_ticks=[r["ticks"] for r in left],switched_ticks=[r["ticks"] for r in right])
    return groups


def verify(folder=DATA, record=False):
    folder = Path(folder).resolve()
    check(not record or not folder.is_relative_to(run.base.study.ROOT),"record outside checkout")
    inputs = {name:run.digest(folder/name) for name in ("identity.json","main.csv","alt.csv")}
    frozen = run.identity()
    check((folder/"identity.json").read_bytes()==run.encoded(frozen),"identity drift")
    parents = run.parents()
    rows = read(folder/"main.csv",parents)
    check((folder/"alt.csv").read_bytes()==run.table(rows,run.HEADER),"alternate disagreement")
    summary = dict(schema="duet.delay.switch.v1",registration=frozen["registration"],sha256=inputs,
                   founders=[p["seed"] for arm,p in parents if arm=="intake"],histories=len(parents),
                   branches=len(rows),world_ticks=sum(p["ticks"] for _,p in parents)+sum(r["ticks"] for r in rows),
                   decisions=sum(p["decisions"] for _,p in parents)+sum(r["decisions"] for r in rows),
                   outcomes=summarize(rows),
                   scope="Selected histories. Times follow founder order in each field. No independent replication.")
    check(all(run.digest(folder/name)==h for name,h in inputs.items()),"input changed during audit")
    path = folder/"summary.json"
    if record:
        run.native.save(path,run.encoded(summary))
    check(path.read_bytes()==run.encoded(summary),"summary drift")
    return summary


def cells_check(folder):
    """Audit the private entry, combined supplement and each branch, including pending queues."""
    from examples.research.duet.experience.duplication.delay.matched.readings import cells

    def silent(agent, genes, clocks, history, hidden):
        check(not any(y for x,y in history),"nonzero silent reading")
        check(cells.reconstruct(genes,clocks,history,True,True)[0]==hidden,"silent sensor reconstruction")

    verify(folder)
    parents = run.parents()
    rows = read(folder/"main.csv",parents)
    report = {}
    for mode in run.base.study.MODES:
        totals = dict(snapshots=0,agents=0,cells=0)
        for i,(arm,parent) in enumerate(parents):
            root = run.path_for(folder/("work-"+mode),arm,parent)
            branches = rows[7*i:7*i+7]
            check(read(root/"branches.csv",[(arm,parent)])==branches, "case receipt drift")

            def raw(name, expected):
                blob = (root/name).read_bytes()
                check(sha256(blob).hexdigest()==expected,"raw receipt drift")
                return blob

            raw("frame",parent["prefix_sha256"])
            entry = raw("frame.entry",parent["entry_sha256"])
            memory = raw("frame.memory",parent["memory_sha256"])
            blocks = cells.split(memory,[parent["active"],*(r["active"] for r in branches[:5])])
            width = cells.verify(entry,blocks[0],tick=57600,active=parent["active"],births=parent["births"],
                                 intake=arm=="intake",observe=silent if arm=="silent" else None)
            check(width==parent["width"],"entry width")
            totals["cells"] += width
            totals["agents"] += parent["active"]
            totals["snapshots"] += 1
            for j,row in enumerate(branches):
                state = raw(f"frame.{j}",row["state_sha256"])
                block = raw(f"frame.{j}.memory",row["memory_sha256"])
                check(state[136:144]==entry[136:144] and (j>=5 or block==blocks[j+1]),"memory or mutation drift")
                # Any living endpoint has run the full 14,400 ticks. The oldest
                # retained reading is at most 18 ticks old, well after the fork.
                active = row["challenge"]=="intake"
                totals["cells"] += cells.verify(state,block,tick=57600+row["ticks"],active=row["active"],
                                                births=parent["births"]+row["births"],intake=active,
                                                observe=None if active else silent)
                totals["agents"] += row["active"]
                totals["snapshots"] += 1
        report[mode] = totals
    check(report["main"]==report["alt"],"cell reconstruction disagreement")
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",nargs="?",type=Path,default=DATA)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--record",action="store_true")
    mode.add_argument("--cells",action="store_true")
    args = cli.parse_args()
    answer = cells_check(args.folder) if args.cells else verify(args.folder,args.record)
    print(json.dumps(answer,sort_keys=True,separators=(",",":")))
