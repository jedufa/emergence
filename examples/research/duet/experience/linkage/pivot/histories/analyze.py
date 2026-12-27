"""Count exact hidden-sign classes split by the other member of each decision pair."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.linkage.pivot.histories import inputs
from examples.research.duet.experience.linkage.pivot.dissect import analyze as decision
from examples.research.duet.experience.linkage import run, verify
from examples.research.duet.experience.origin_link import trace
from examples.research.duet.experience.upkeep.run import require
from examples.research.duet.experience.opening.gradual.audit import table

OUTCOMES=("signs","contrasts","actions")


def read_pools(folder,selected):
    expected=run.sources()
    populations={int(r["seed"]):int(r["at57600"]) for r in run.read(run.PRIOR/"origins.csv")}
    counts=run.read(folder/"frames.csv")
    require([int(r["seed"]) for r in counts]==list(expected),"frame order")
    totals={}
    for row in counts:
        seed=int(row["seed"])
        lengths=tuple(int(row[f"length_{i}"]) for i in range(7))
        require(row["sha256"]==expected[seed] and populations[seed]==int(row["active"])==sum(lengths)
                and min(lengths)>=0 and 1<=int(row["unique"])<=sum(lengths),"entry census")
        totals[seed]=lengths
    totals[0]=tuple(map(sum,zip(*totals.values())))
    pools=defaultdict(dict)
    paths=sorted(folder.glob("balances_*.csv"))
    for path in paths:
        for record in verify.read_rows(path.read_bytes(),inputs.COLUMN):
            p,seed,uid,count=map(int,(record[k] for k in inputs.COLUMN[:-1]))
            seq=tuple(map(int,record["balances"].split()))
            require(p in selected|{0} and (not p or seed==p) and seed in expected and 256<uid
                    and count>0 and len(seq)<=6 and seq not in pools[p],"invalid history")
            pools[p][seq]=(count,seed,uid)
    require(set(pools)==selected|{0},"pool membership")
    for p,values in pools.items():
        lengths=Counter()
        for seq,(count,_,_) in values.items():
            lengths[len(seq)]+=count
            require(count<=pools[0][seq][0],"local count exceeds pooled count")
        require(tuple(lengths[i] for i in range(7))==totals[p],"sequence counts")
    for row in counts:
        seed=int(row["seed"])
        if seed in selected:
            require(len(pools[seed])==int(row["unique"]),"local unique count")
    return pools


def context(v,arm):
    n,c=decision.decode(v[arm])
    # Store only nonzero incoming links. Indices run in feedforward order.
    drives=[(c["input",i],[(j,c["edge",i,j]) for j in range(i) if c["edge",i,j]]) for i in range(n)]
    outputs=[[c["motor",i,k]*v["gain"] for k in range(7)] for i in range(n)]
    def read(seq):
        h=[0]*n
        for x in reversed(seq):
            updated=[]
            for raw,edges in drives:
                q=raw*x
                for j,weight in edges:
                    q+=h[j]*weight
                updated.append(1023 if q>1023 else -1023 if q< -1023 else q)
            h=updated
        state=tuple(trace.sign(q) for q in h)
        scores=v["native"].copy()
        for sign,motors in zip(state,outputs):
            if sign:
                for k,weight in enumerate(motors):
                    scores[k]+=sign*weight
        contrasts=tuple(x-scores[0] for x in scores)
        return state,contrasts,contrasts.index(max(contrasts))
    return read


def project(pool,n):
    observations={}
    for seq,(count,seed,uid) in sorted(pool.items()):
        if len(seq)<n:
            continue
        key=seq[:n]
        total,origin,agent=observations.get(key,(0,seed,uid))
        observations[key]=(total+count,*min((origin,agent),(seed,uid)))
    return observations


def survey(records,reverse):
    old,new=(1,0) if reverse else (0,1)
    groups=defaultdict(list)
    changed=0
    for sequence,pair in records.items():
        groups[sequence[0],pair[old][0]].append(sequence)
        changed+=pair[0][-1]!=pair[1][-1]
    totals=dict(distinct=len(records),changed=changed,classes=len(groups),multiple=0,
                signs=0,contrasts=0,actions=0)
    witnesses={}
    for seqs in groups.values():
        if len(seqs)<2:
            continue
        totals["multiple"]+=1
        first,*rest=sorted(seqs)
        require(all(records[i][old]==records[first][old] for i in rest),"changed within old class")
        for index,name in enumerate(OUTCOMES):
            last=next((x for x in rest if records[first][new][index]!=records[x][new][index]),None)
            if last:
                totals[name]+=1
                pair=(first,last)
                witnesses[name]=min(witnesses.get(name,pair),pair)
    require(totals["actions"]<=totals["contrasts"]<=totals["signs"]<=totals["multiple"],
            "invalid split hierarchy")
    return totals,witnesses


def witness(v,sequence,pair,origin):
    count,seed,uid=origin
    subject=dict(v,balances=sequence)
    result=dict(balances=list(sequence),count=count,seed=seed,uid=uid)
    for arm,values in zip(("low","high"),pair,strict=True):
        state,scores=decision.evaluate(*decision.decode(v[arm]),subject)
        require((tuple(map(trace.sign,state)),tuple(s-scores[0] for s in scores),
                 scores.index(max(scores)))==values,"different independent replay")
        result[arm]=dict(hidden=state,scores=scores,winner=values[-1])
    return result


def compare(seed,field,v,pools):
    n=len(v["balances"])
    require(n>0 and n==min(v["age"],6),"unavailable first observation")
    target=v["balances"][0]
    both=[context(v,side) for side in ("low","high")]
    require([fn(v["balances"])[2] for fn in both]==[v["low_action"],v["high_action"]],
            "different factual actions")
    full=project(pools[0],n)
    readings={seq:tuple(fn(seq) for fn in both) for seq in sorted(full)}
    for label,history in [("own",project(pools[seed],n)),("all",full)]:
        for focus in ("matched","wider"):
            subset={s:readings[s] for s in history if focus=="wider" or s[0]==target}
            for reverse in (False,True):
                base=dict(seed=seed,field=field,uid=v["uid"],length=n,current=target,
                          pool=label,context=focus,starting="high" if reverse else "low")
                obs=sum(history[s][0] for s in subset)
                counts,pairs=survey(subset,reverse)
                examples=[dict(**base,changed=name,
                               pair=[witness(v,s,subset[s],history[s]) for s in pair])
                          for name,pair in pairs.items()]
                yield dict(**base,records=obs,**counts),examples


def analyze(folder,cases):
    pools=read_pools(folder,inputs.selected(cases))
    rows,examples=[],[]
    for name in sorted(cases.glob("*.json")):
        case=json.loads(name.read_text())
        for obs in case["observations"]:
            for row,proof in compare(case["seed"],case["field"],obs,pools):
                rows.append(row)
                examples.extend(proof)
    outputs={"contexts.csv":table(rows),"witnesses.json":(json.dumps(examples,indent=2)+"\n").encode()}
    ledger=dict(contexts=len(rows),witnesses=len(examples),plan=verify.encode((HERE/"PLAN.md").read_bytes()),
                inputs={f.name:verify.encode(f.read_bytes()) for f in sorted(folder.iterdir())},
                cases={f.name:verify.encode(f.read_bytes()) for f in sorted(cases.glob("*.json"))},
                reports={name:verify.encode(data) for name,data in outputs.items()})
    outputs["records.json"]=(json.dumps(ledger,indent=2)+"\n").encode()
    return outputs


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=inputs.DATA)
    cli.add_argument("--cases",type=Path,default=inputs.CASES)
    cli.add_argument("--write",type=Path)
    args=cli.parse_args()
    outputs=analyze(args.data,args.cases)
    if args.write:
        args.write.mkdir(parents=True)
        for k,b in outputs.items():
            (args.write/k).write_bytes(b)
    else:
        for k,b in outputs.items():
            require((HERE/"reports"/k).read_bytes()==b,"different history result "+k)
    print("Matched personal histories, both directions, and all witness replays.")


if __name__=="__main__":
    main()
