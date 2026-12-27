"""Summarize first carriers and endpoint ancestry over all acquisition origins."""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin import trace



def orientation(row):
    """Sign of the delta unit's isolated gather-versus-rest shift."""
    g=trace.genome(row["copy0"],row["copy1"])
    r=row["receiver"]
    assert r in (0,1)
    value=g[r]*(g[8+2*5+r]-g[8+r])
    return int(value>0)-int(value<0)


def direction(rows):
    shifts=[orientation(x) for x in rows]
    return dict(positive=shifts.count(1),neutral=shifts.count(0),reversed=shifts.count(-1))


def summary(data):
    for stage in trace.STAGES:
        for motif in trace.MOTIFS:
            for k,root in enumerate(("first","any","continuous","unchanged")):
                all_rows=[d[stage,motif,k] for d in data]
                active=[x for x in all_rows if x["carriers"]]
                events=[x for x in all_rows if x["tick"]]
                timings=[x["tick"] for x in events]
                first=[d[stage,motif,0]["tick"] for d in data if d[stage,motif,k]["carriers"]]
                delayed=[x["tick"]-t for x,t in zip(active,first)]
                yield dict(stage=stage,motif=motif,root=root,
                           origins=len(all_rows),present=len(events),
                           median=median(timings) if timings else "",
                           earliest=min(timings,default=""),latest=max(timings,default=""),
                           host_births=sum(t>14400 for t in timings),
                           carrier_origins=len(active),carriers=sum(x["carriers"] for x in active),
                           first_retained=sum(x[("descendants","continuous","unchanged")[k-1]]>0
                                              for x in active) if k else "",
                           carrier_median=median([x["tick"] for x in active]) if active else "",
                           delay_median=median(delayed) if delayed else "",
                           **direction(events),
                           **{"carrier_"+key:value for key,value in direction(active).items()},
                           **{key:sum(x["route"]==key for x in events) for key in trace.ROUTES},
                           **{"all_"+key:sum(x[key] for x in all_rows) for key in trace.ROUTES})



def examples(data):
    """Lowest donor index for each observed first motor route."""
    seen=set()
    for d in data:
        row=d["donor","motor",0]
        if not row["tick"] or row["route"] in seen:
            continue
        seen.add(row["route"])
        pre=(row["a"+str(row["select_a"])], row["b"+str(row["select_b"])])
        for role, copies in (("parent_a",(row["a0"],row["a1"])),
                             ("parent_b",(row["b0"],row["b1"])),
                             ("selected",pre),("child",(row["copy0"],row["copy1"]))):
            g=trace.genome(*copies)
            r,active=trace.motif(g)
            out={k:row[k] for k in ("seed","host","route","tick","uid","a","b","select_a","select_b")}
            out.update(role=role, copy0=copies[0], copy1=copies[1], receiver=r, varied=active)
            out.update(zip("input0 input1 rank0 rank1 h00 h01 h10 h11".split(),g[:8]))
            out.update({f"score{k}_unit{i}":g[8+2*k+i] for k in range(7) for i in (0,1)})
            yield out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("records",type=Path)
    p.add_argument("--examples",action="store_true")
    args=p.parse_args()
    records=trace.load(trace.cases(args.panel),args.records)
    rows=list(examples(records) if args.examples else summary(records))
    w=csv.DictWriter(sys.stdout,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
