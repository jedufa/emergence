"""Reconstruct retained focal values and signs from the two recorded ancestries."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.linkage.pivot.ancestry import record
from examples.research.duet.experience.linkage.pivot.dissect import analyze as choices
from examples.research.duet.experience.linkage.pivot import audit, study
from examples.research.duet.experience.linkage import verify
from examples.research.duet.experience.origin_link import trace
from examples.research.duet.experience.upkeep.run import require
from examples.research.duet.experience.opening.gradual.audit import table


def mutation(n,bases,key,uid,side):
    """Advance the whole pre-challenge strand, independently of the C++ population."""
    names=trace.layout(n)
    require(len(names)==len(bases),"wrong old width")
    values=dict(zip(names,bases,strict=True))
    order=trace.OLD+list(names[22:])
    for p in range(0,len(order),4):
        words=trace.draws(key,0x71cf03,uid,side,p//4)
        for k,r in zip(order[p:p+4],words):
            if k in values and r%1024<8:
                values[k]=trace.clip(values[k]+(1 if r&1024 else -1),3)
    r=trace.draws(key,0x71d101,uid,side)[0]%1024
    n=min(6,max(0,n+int(r<24)-int(24<=r<48)))
    return n,[values.get(k,0) for k in trace.layout(n)]


def retained(exact,sign,prior,now,mark):
    if not now:
        return {},{}
    for i,x in enumerate(now):
        if not prior or prior[i]!=x:
            exact[i]=mark
        if not prior or trace.sign(prior[i])!=trace.sign(x):
            sign[i]=mark
    return exact,sign


def inspect(case,branch,high):
    seed=case["seed"]
    event=case["event"]
    row=event["row"]
    limit=case["high"]-int(not high)
    start,stop=len(trace.layout(row)),len(trace.layout(row+1))
    uid,side=branch["founder"],branch["side"]
    require(1<=uid<=256 and side in (0,1),"founder")
    width=clock=before=late=switches=0
    bases=[]
    prior=[]
    exact,sign={},{}
    for transmission in branch["path"]:
        next_id,step,*_=transmission
        child_side=transmission[-1]
        via=record.transmission(seed,row,limit,transmission)
        require((via["parent"],via["donor"],via["selected_width"])==(uid,side,width)
                and clock<step and before<=transmission[4],"broken ancestry")
        if step<=57600:
            width,bases=mutation(width,bases,record.draw_key(seed,step),next_id,child_side)
            now=bases[start:stop]
            mark=(step,next_id,child_side)
            if now and not prior:
                growth=mark
            exact,sign=retained(exact,sign,prior,now,mark)
            prior=now
        else:
            if not late:
                require(branch["entry"]==dict(uid=uid,side=side,width=width,bases=bases),
                        "different pre-challenge strand")
            require(width>row and via["ordinary_width"]>row and len(prior)==stop-start,
                    "absent challenge packet")
            width=via["ordinary_width"]
            switches+=via["donor"]!=via["ordinary"]
            late+=1
        clock,uid,side,before=step,next_id,child_side,transmission[4]
    require(late and (clock,uid,side)==(event["step"],event["child"],event["side"])
            and via["ordinary"]==event["original"] and via["proposal"]==case["high"]
            and via["donor"]==int(high)^event["original"]
            and prior==event["packet_after" if high else "packet_before"],
            "different inherited row")
    summary=dict(founder=branch["founder"],founder_side=branch["side"],source_uid=branch["entry"]["uid"],
                 source_side=branch["entry"]["side"],growth_step=growth[0],growth_uid=growth[1],
                 growth_side=growth[2],transmissions=len(branch["path"]),
                 challenge=late,switched=switches)
    return summary,exact,sign


def compare(case,saved,observations,source):
    seed,field=case["seed"],case["field"]
    event=case["event"]
    require(saved["seed"]==seed and saved["field"]==field and saved["columns"]==record.FIELDS
            and saved["source"]==source[seed] and saved["low_hash"]==event["low"]
            and saved["high_hash"]==event["high"] and audit.digest(saved["tape"])
            and saved["births"]>=event["child"]-256,"wrong lineage inputs")
    direct=[v for v in choices.review(case,observations) if v["direct"] and v["localized"]]
    require(len(direct)<=1,"duplicate child")
    required=set(direct[0]["required_at_high"].split()) if direct else set()
    rows=[]
    markers=[]
    positions=list(audit.coefficients(event["row"],event["packet_before"],
                                     event["packet_after"],event["partner"]))
    require(required<={p["locus"] for p in positions if p["changed_expression"]},"irrelevant gene")
    for side in ("low","high"):
        high=side=="high"
        summary,exact,sign=inspect(case,saved[side],high)
        key=dict(seed=seed,field=field,child=event["child"],row=event["row"],path=side)
        select=[]
        for p in positions:
            i=p["offset"]
            x=p["after" if high else "before"]
            needed=p["locus"] in required
            if needed and x:
                select.append(i)
            markers.append(dict(**key,locus=p["locus"],value=x,required_at_high=int(needed),
                                exact_step=exact[i][0],exact_uid=exact[i][1],exact_side=exact[i][2],
                                sign_step=sign[i][0],sign_uid=sign[i][1],sign_side=sign[i][2]))
        rows.append(dict(**key,**summary,direct=int(bool(direct)),required=len(required),
                         required_nonzero=len(select),exact_steps=len({exact[i] for i in select}),
                         sign_steps=len({sign[i] for i in select})))
    return rows,markers


def analyze(data,cases,dissect):
    expected={f.name for f in cases.glob("*.json")}
    require(expected and {f.name for f in data.iterdir()}==expected,"ancestry membership")
    source=study.run.sources()
    paths=[]
    origins=[]
    files={}
    for name in sorted(expected):
        baseline=(cases/name).read_bytes()
        record_data=(data/name).read_bytes()
        decisions=(dissect/name).read_bytes()
        p,m=compare(json.loads(baseline),json.loads(record_data),json.loads(decisions),source)
        paths.extend(p)
        origins.extend(m)
        files[name]=dict(case=verify.encode(baseline),lineage=verify.encode(record_data),
                         decisions=verify.encode(decisions))
    out={"paths.csv":table(paths),"changes.csv":table(origins)}
    receipt=dict(cases=len(expected),paths=len(paths),addresses=len(origins),
                 recorded_transmissions=sum(r["transmissions"] for r in paths),
                 plan=verify.encode((HERE/"PLAN.md").read_bytes()),
                 results={k:verify.encode(v) for k,v in out.items()},files=files)
    out["records.json"]=(json.dumps(receipt,indent=2)+"\n").encode()
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=HERE/"data")
    cli.add_argument("--cases",type=Path,default=HERE.parent/"data")
    cli.add_argument("--dissect",type=Path,default=choices.HERE/"data")
    cli.add_argument("--write",type=Path)
    args=cli.parse_args()
    outputs=analyze(args.data,args.cases,args.dissect)
    if args.write:
        args.write.mkdir(parents=True)
        for k,b in outputs.items():
            (args.write/k).write_bytes(b)
    else:
        for k,b in outputs.items():
            require((HERE/"reports"/k).read_bytes()==b,"different report "+k)
    print("Matched the exact ancestral source strands and all retained packet differences.")


if __name__=="__main__":
    main()
