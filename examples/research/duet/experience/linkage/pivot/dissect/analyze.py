"""Recompute all private coefficient substitutions without C++ or saved world frames."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.linkage.pivot import audit, study
from examples.research.duet.experience.linkage import verify
from examples.research.duet.experience.origin_link import trace
from examples.research.duet.experience.upkeep.run import require
from examples.research.duet.experience.opening.gradual.audit import table


def decode(circuit):
    strands=circuit["strands"]
    require(len(strands)==2,"strand pair required")
    widths={len(trace.layout(n)):n for n in range(7)}
    sums={}
    for s in strands:
        require(len(s) in widths and all(type(x)==int and -3<=x<=3 for x in s),"strand extent")
        for label,x in zip(trace.layout(widths[len(s)]),s,strict=True):
            sums[label]=sums.get(label,0)+x
    n=max(widths[len(s)] for s in strands)
    expressed={}
    for key in trace.layout(n):
        if key[0]=="input" or (key[0]=="edge" and key[1]>key[2]):
            expressed[key]=trace.sign(sums[key])
        elif key[0]=="motor":
            expressed[key]=sums[key]
    return n,expressed


def evaluate(n,coeffs,v):
    # The most recent reading is first in the record. Step in time order.
    h=[0]*n
    for balance in reversed(v["balances"]):
        h=[trace.clip(coeffs["input",i]*balance+
                      sum(coeffs["edge",i,j]*h[j] for j in range(i)),1023)
           for i in range(n)]
    scores=[v["native"][k]+v["gain"]*sum(trace.sign(h[i])*coeffs["motor",i,k] for i in range(n))
            for k in range(7)]
    return h,scores


def localized(e,v):
    r=e["row"]
    start,stop=len(trace.layout(r)),len(trace.layout(r+1))
    sides=[]
    for i,(before,after) in enumerate(zip(v["low"]["strands"],v["high"]["strands"],strict=True)):
        if before==after:
            continue
        if before[:start]!=after[:start] or before[stop:]!=after[stop:]:
            return False
        if before[start:stop]!=e["packet_before"] or after[start:stop]!=e["packet_after"]:
            return False
        sides.append(i)
    if v["uid"]==e["child"]:
        if sides!=[e["side"]]:
            return False
        other=v["low"]["strands"][1-sides[0]]
        require((other[start:stop] or None)==e["partner"],"opposite strand mismatch")
    return bool(sides)


def effects(answers,terms):
    require(len(answers)==2**len(terms) and answers[0]!=answers[-1],"endpoints")
    low,high=answers[0],answers[-1]
    full=len(answers)-1
    def names(target,predicate):
        return " ".join(name for i,name in enumerate(terms) if predicate(answers[target^(1<<i)]))
    return dict(assignments=len(answers),low=answers.count(low),high=answers.count(high),
                other=sum(v not in (low,high) for v in answers),
                to_high=min(i.bit_count() for i,a in enumerate(answers) if a==high),
                to_low=min((full-i).bit_count() for i,a in enumerate(answers) if a==low),
                alone_to_high=names(0,lambda x:x==high),alone_to_low=names(full,lambda x:x==low),
                required_at_high=names(full,lambda x:x!=high),required_at_low=names(0,lambda x:x!=low))


def observe(e,v):
    require(0<=v["slot"]<512 and v["gain"]==96 and len(v["native"])==7 and v["native"][0]==0
            and 0<=v["age"]<=511 and len(v["balances"])==min(v["age"],6),"invalid observation")
    if v["uid"]==e["child"]:
        require(v["age"]==v["step"]-e["step"]-1,"newborn chronology")
    lo,hi=decode(v["low"]),decode(v["high"])
    a,b=evaluate(*lo,v),evaluate(*hi,v)
    for (state,scores),key in [(a,"low"),(b,"high")]:
        require(state==v[key]["hidden"] and scores.index(max(scores))==v[key+"_action"],
                "factual action or hidden values")
    if not localized(e,v):
        require(v["actions"]=="-","unlocalized intervention")
        return None
    n,old=lo
    new=hi[1]
    diff=[k for k in old if old[k]!=new[k]]
    require(lo[0]==hi[0] and 1<=len(diff)<=13 and all(k[1]==e["row"] for k in diff),
            "different row")
    names=["_".join(map(str,label)) for label in diff]
    winners=[]
    tied=[]
    for mask in range(1<<len(diff)):
        mixed=old.copy()
        for i,k in enumerate(diff):
            if mask>>i&1:
                mixed[k]=new[k]
        _,score=evaluate(n,mixed,v)
        winners.append(score.index(max(score)))
        tied.append(score.count(max(score)))
    require(v["actions"]=="".join(map(str,winners)),"independent choice mismatch")
    return dict(terms=" ".join(names),size=len(names),ties=sum(t>1 for t in tied),
                multiplicities="".join(map(str,tied)),low_scores=" ".join(map(str,a[1])),
                high_scores=" ".join(map(str,b[1])),**effects(winners,names))


def review(case,record):
    e=case["event"]
    require((case["seed"],case["field"])==(record["seed"],record["field"])
            and (e["low"],e["high"])==(record["birth_low"],record["birth_high"])
            and all(audit.digest(record[k]) for k in ("prior_low","prior_high","prior_native")),
            "case identity")
    for action,v in zip(case["choices"],record["observations"],strict=True):
        require(all(v[k]==action[k] for k in study.ACTION),"choice record mismatch")
        evidence=observe(e,v)
        fields=("terms size ties multiplicities low_scores high_scores assignments low high other "
                "to_high to_low alone_to_high alone_to_low required_at_high required_at_low").split()
        yield dict(seed=case["seed"],field=case["field"],birth=e["step"],child=e["child"],row=e["row"],
                   direct=int(e["child"]==v["uid"]),**action,localized=int(bool(evidence)),
                   **(evidence or dict.fromkeys(fields,"")))


def analyze(folder,cases):
    expected={f.name for f in cases.glob("*.json")}
    require(expected and {f.name for f in folder.iterdir()}==expected,"missing or extra replay")
    records=[]
    files={}
    for name in sorted(expected):
        baseline=(cases/name).read_bytes()
        replay=(folder/name).read_bytes()
        v=json.loads(replay)
        require(replay==(json.dumps(v,indent=2)+"\n").encode(),"noncanonical observation")
        records.extend(review(json.loads(baseline),v))
        files[name]=dict(case=verify.encode(baseline),capture=verify.encode(replay))
    summary=table(records)
    receipt=dict(choices=len(records),direct=sum(r["direct"] for r in records),
                 localized=sum(r["localized"] for r in records),
                 subsets=sum(r["assignments"] or 0 for r in records),
                 plan=verify.encode((HERE/"PLAN.md").read_bytes()),
                 summary=verify.encode(summary),files=files)
    return {"effects.csv":summary,"records.json":(json.dumps(receipt,indent=2)+"\n").encode()}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases",type=Path,default=HERE.parent/"data")
    cli.add_argument("--data",type=Path,default=HERE/"data")
    cli.add_argument("--write",type=Path)
    args=cli.parse_args()
    outputs=analyze(args.data,args.cases)
    if args.write:
        args.write.mkdir(parents=True)
        for name,body in outputs.items():
            (args.write/name).write_bytes(body)
    else:
        for name,body in outputs.items():
            require((HERE/"reports"/name).read_bytes()==body,"different "+name)
    print("Recomputed every recorded intervention and both factual choices.")


if __name__=="__main__":
    main()
