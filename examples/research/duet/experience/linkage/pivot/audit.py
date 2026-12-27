"""Reproduce the conditional row-switch tests from the branch tables and recorded paths."""
import argparse
from fractions import Fraction
import json
from math import comb
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.linkage.pivot import study
from examples.research.duet.experience.linkage import run, verify
from examples.research.duet.experience.origin_link import trace
from examples.research.duet.experience.upkeep.analyze import exact, require
from examples.research.duet.experience.opening.gradual.audit import table


def digest(value):
    return bool(re.fullmatch("[0-9a-f]{64}",value))


def stats(row,start):
    require(all(type(row[k])==int and row[k]>=0 for k in study.STATS)
            and row["start"]==start and start<start+row["ticks"]<=72000
            and (not row["living"] or start+row["ticks"]==72000)
            and row["living"]<=512 and row["ticks"]<=row["decisions"]<=512*row["ticks"]
            and row["paid"]<=row["decisions"] and row["births"]*2<=row["decisions"]
            and digest(row["digest"]),"invalid history")


def bracket(ends,points):
    """Check all reconstructed intervals independently from the recorded prefix lengths."""
    require(len(points)>=2,"missing treatment endpoint")
    low,high=points[:2]
    for point in points:
        stats(point,57600)
        require(0<=point["applied"]<=point["proposals"]<=point["births"]*10,"invalid cutoff")
    for p,end in zip((low,high),ends,strict=True):
        require(all(p[k]==v for k,v in end.items()),"main endpoint mismatch")
    require(low["applied"]==0 and high["proposals"]==high["applied"]>0
            and bool(low["living"])!=bool(high["living"]),"invalid endpoints")
    for row in points[2:]:
        require(high["applied"]-low["applied"]>1 and
                0<=low["applied"]+high["applied"]-2*row["applied"]<=1,
                "unexpected midpoint")
        if bool(row["living"])==bool(low["living"]):
            low=row
        else:
            high=row
    require(high["applied"]==low["applied"]+1 and low["proposals"]>=high["applied"],
            "missing adjacent trials")
    return low,high


def coefficients(row,before,after,other):
    """Decode both physical and expressed values using the independent diploid oracle."""
    packet=trace.layout(row+1)[len(trace.layout(row)):]
    if other is None:
        other=[0]*len(packet)
    for values in (before,after,other):
        require(len(values)==len(packet) and all(type(x)==int and -3<=x<=3 for x in values),
                "bad packet")
    for i,(locus,a,b,c) in enumerate(zip(packet,before,after,other,strict=True)):
        if a==b:
            continue
        def value(x):
            if locus[0]=="input" or (locus[0]=="edge" and locus[1]>locus[2]):
                return trace.sign(x+c)
            if locus[0]=="motor":
                return x+c
            return ""
        yield dict(offset=i,locus="_".join(map(str,locus)),before=a,after=b,opposite=c,
                   expression_before=value(a),expression_after=value(b),
                   changed_expression=int(value(a)!=value(b)))


def validate_birth(seed,e,actions):
    require(e["side"] in (0,1) and 1<=e["row"]<=5 and 57600<e["step"]<72000
            and 0<e["parent_a"]<e["parent_b"]<e["child"]
            and e["original"] in (0,1) and e["byte_offset"]>=trace.NATIVE_BYTES+4
            and all(digest(e[k]) for k in ("native","low","high")) and e["low"]!=e["high"],
            "invalid birth")
    require(study.donor(seed,e)==(e["choice_draw"],e["swap_draw"]),"incorrect counter")
    require(actions and len({a["uid"] for a in actions})==len(actions)
            and all(e["step"]<a["step"]==actions[0]["step"]<=72000 and
                    0<=a["site"]<1024 and 0<=a["low_action"]<7 and 0<=a["high_action"]<7
                    and a["low_action"]!=a["high_action"] for a in actions),"invalid choice")
    changes=list(coefficients(e["row"],e["packet_before"],e["packet_after"],e["partner"]))
    require(changes,"identical packets")
    if any(a["uid"]==e["child"] for a in actions):
        require(any(c["changed_expression"] for c in changes),"child choice without circuit change")
    return changes


def replays(seed,field,e,ends,low,high):
    expected=[field,*study.keys(seed,field)]
    for endpoint,outcomes in zip(ends,[low,high],strict=True):
        require([v["field"] for v in outcomes]==expected,"wrong future fields")
        for v in outcomes:
            stats(v,e["step"])
        first=outcomes[0]
        require(first["digest"]==endpoint["digest"] and endpoint["living"]==first["living"]
                and first["start"]+first["ticks"]==57600+endpoint["ticks"]
                and first["births"]<endpoint["births"],"invalid continuation")
    for k in ["births","ticks","decisions","paid"]:
        require(ends[0][k]-low[0][k]==ends[1][k]-high[0][k],"prefix disagreement")


def paired(low,high,family):
    require(family>0 and len(low)==len(high)==17,"incomplete family")
    outcomes=[(int(a["living"]>0),int(b["living"]>0)) for a,b in zip(low,high,strict=True)]
    left,right=outcomes[0]
    require(left!=right,"missing discovery contrast")
    new=outcomes[1:]
    low_only,high_only=new.count((1,0)),new.count((0,1))
    both,neither=new.count((1,1)),new.count((0,0))
    n=high_only+low_only
    p=Fraction(sum(comb(n,i) for i in range(n+1) if abs(n-2*i)>=abs(low_only-high_only)),2**n)
    ref=exact([b-a for a,b in new])
    require((high_only,low_only,float(p))==(ref["wins"],ref["losses"],ref["p"]),"sign test check")
    adjusted=min(Fraction(1),p*family)
    return dict(discovery="high" if right else "low",low_alive=low_only+both,high_alive=high_only+both,
                low_only=low_only,high_only=high_only,both=both,neither=neither,
                direction=("tie" if high_only==low_only else
                           "same" if (high_only>low_only)==bool(right) else "opposite"),
                p=float(p),adjusted=float(adjusted),passed=int(adjusted<Fraction(1,20)))


def check(task,case,family):
    seed,field,expected=task
    require((case["seed"],case["field"])==(seed,field),"wrong discovery field")
    endpoints=bracket(expected,case["cutoffs"])
    high=endpoints[1]["applied"]
    require(high==case["high"],"wrong selected event")
    event,actions=case["event"],case["choices"]
    changes=validate_birth(seed,event,actions)
    low_results,high_results=case["low_fields"],case["high_fields"]
    replays(seed,field,event,endpoints,low_results,high_results)
    index=dict(seed=seed,field=field,child=event["child"],step=event["step"],
               side=event["side"],row=event["row"])
    stats_row=dict(**index,cutoffs=len(case["cutoffs"]),high=high,switched=expected[1]["applied"],
                   changes=len(changes),expressed=sum(x["changed_expression"] for x in changes),
                   first_choice=actions[0]["step"],first_differences=len(actions),
                   child_first=int(any(a["uid"]==event["child"] for a in actions)),
                   low_initial=low_results[0]["living"],high_initial=high_results[0]["living"],
                   **paired(low_results,high_results,family))
    return stats_row,[dict(**index,**c) for c in changes]


def rebuild(tasks,folder,ledger):
    paths=[f"{seed}_{field}.json" for seed,field,_ in tasks]
    require(len(tasks)==len(set(paths)) and {p.name for p in folder.iterdir()}==set(paths),
            "missing or extra case")
    tests,edits,files=[],[],{}
    for task,name in zip(tasks,paths,strict=True):
        data=(folder/name).read_bytes()
        files[name]=verify.encode(data)
        case=json.loads(data)
        require((json.dumps(case,indent=2)+"\n").encode()==data,"noncanonical case")
        row,changes=check(task,case,len(tasks))
        tests.append(row)
        edits.extend(changes)
    output={"tests.csv":table(tests),"changes.csv":table(edits)}
    receipt=dict(transitions=len(tasks),origins=len({t[0] for t in tasks}),
                 original=sum(a==b for a,b,_ in tasks),new_pairs=16*len(tasks),
                 cutoffs=sum(x["cutoffs"] for x in tests),physical_loci=len(edits),
                 expressed=sum(x["changed_expression"] for x in edits),
                 plan=verify.encode((HERE/"PLAN.md").read_bytes()),
                 panel=verify.encode(ledger.read_bytes()),cases=files,
                 reports={name:verify.encode(data) for name,data in output.items()})
    output["records.json"]=(json.dumps(receipt,indent=2)+"\n").encode()
    return output


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases",type=Path,default=HERE/"data")
    cli.add_argument("--reports",type=Path,default=HERE/"reports")
    cli.add_argument("--write",type=Path,help="new output directory for recomputed tables")
    cli.add_argument("--archive",type=Path)
    args=cli.parse_args()
    study.assignments(args.archive)
    source=run.sources(args.archive)
    tasks=study.roster(verify.saved_records(verify.DATA,source))
    output=rebuild(tasks,args.cases,verify.DATA/"records.json")
    if args.write:
        args.write.mkdir(parents=True)
        for k,b in output.items():
            (args.write/k).write_bytes(b)
    else:
        require({p.name for p in args.reports.iterdir()}==set(output),"report membership")
        for k,b in output.items():
            require((args.reports/k).read_bytes()==b,"different report "+k)
    print(f"Matched {len(tasks)} selected cases with {len(tasks)*16} new paired futures.")


if __name__=="__main__":
    main()
