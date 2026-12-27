"""Audit the complete one-time panel, preserving each shared-prefix failure."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import run as r
from examples.research.duet.experience.opening import follow, long_analysis
from examples.research.duet.experience.origin_link.trace import require


def read(path,header):
    with path.open(newline="") as src:
        it=csv.reader(src)
        require(next(it,None)==header,"schema "+path.name)
        rows=list(it)
        require(all(len(row)==len(header) for row in rows),"row length")
        return rows


def summary(seed,dev,windows,traces,key,label,config="S2400"):
    phase="third" if label=="third" else "hard"
    require(all(v[:2]==[str(key),label] for v in windows+traces),"wrong treatment")
    spec=follow.SOLO[:24]+[(phase,j) for j in range(1,5)]
    v=long_analysis.validate(seed,config,dev+[x[2:] for x in windows],spec=spec)
    marks=[]
    for i,rec in enumerate(traces):
        x=dict(zip(r.CENSUS[2:],map(int,rec[2:]),strict=True))
        require(min(x.values())>=0 and x["part"]==i and
                x["live"]==(v[phase,i]["active"] if i else v["source",24]["active"])
                and x["newborns"]==(v[phase,i]["births"] if i else 0),"trace chronology")
        require(x["complete"]<=x["linked"]<=x["marked"]<=x["live"]
                and x["marked"]<=x["sites"]<=180*x["marked"]
                and x["overlap"]<=min(x["linked"],x["pattern"])<=x["pattern"]<=x["live"]
                and x["origins"]<=2*x["linked"] and bool(x["origins"])==bool(x["linked"])
                and x["passed"]+x["lost"]<=180*x["newborns"],"trace accounting")
        if i:
            old=marks[-1]
            require(x["sites"]<=old["sites"]+x["passed"]-x["restored"]
                    and x["origins"]<=old["origins"]
                    and bool(x["longest"])==bool(x["linked"]),"mark creation or ancestry")
            if not old["sites"]:
                require(not x["passed"]+x["lost"],"lost marks reappear")
            if label in r.UNDO and i>=2:
                require(not x["linked"] and (label!="undoIR" or not x["marked"]),"restoration")
        require(not x["restored"] or (i==2 and label in r.UNDO),"unscheduled restoration")
        marks.append(x)
    w=[v[phase,i] for i in range(1,5)]
    end=marks[-1]
    result=dict(seed=seed,field=key,mode=label,edited=marks[0]["marked"],initial_sites=marks[0]["sites"],
                after3600=marks[1]["live"],restored=marks[2]["restored"],
                end_tick=w[-1]["start"]+w[-1]["ticks"],alive=end["live"])
    for k in ("births","decisions","point_changes","altered","probes","favors","avoids"):
        result[k]=sum(row[k] for row in w)
    result.update({k:end[k] for k in r.CENSUS[4:12]})
    for k in ("passed","lost"):
        result[k]=sum(row[k] for row in marks)
    return result


def audit(root,archive=None):
    dev=read(root/"development.csv",follow.HEADER)
    windows=read(root/"windows.csv",["field","mode",*follow.HEADER])
    traces=read(root/"traces.csv",r.CENSUS)
    require(len(dev)==24 and dev[0][0]==r.PREFIX and len(windows)==468 and len(traces)==585,"coverage")
    controls={}
    if archive:
        import json
        p="filters/joint/panel.csv"
        ref=json.loads((HERE.parents[1]/"OPPORTUNITY_MEASUREMENTS.json").read_text())["sha256"]
        require(sha256((archive/p).read_bytes()).hexdigest()==ref[p],"archive hash")
        with (archive/p).open(newline="") as f:
            old=list(csv.DictReader(f))
        def standard(rec):
            require(rec["source_sha256"]==r.s.SOURCE,"archive source")
            return [rec[x] for x in follow.HEADER]
        require(dev==[standard(row) for row in old[:24]],"development changed")
        controls={key:[standard(row) for row in old if row["mode"]=="0" and int(row["field"])==key]
                  for key in r.FIELDS}
    edits=r.edits()
    out=[]
    for key in r.FIELDS:
        blocks={}
        for label in r.ARMS:
            i=len(out)
            w,t=windows[4*i:4*i+4],traces[5*i:5*i+5]
            x=summary(r.s.SEED,dev,w,t,key,label)
            require(x["initial_sites"]==len(edits[label]) and
                    x["edited"]==len({v[0] for v in edits[label]}),"wrong edit count")
            if label=="base" and archive:
                require([rec[2:] for rec in w]==controls[key],"intact mismatch")
            if label=="sham":
                # The inherited silent alleles can clip at +/-3 when a mutation is proposed.
                # Preserve actual point-change counts in both raw and derived tables.
                for new,base in zip(w,blocks["base"][0],strict=True):
                    for k,u,v in zip(follow.HEADER,new[2:],base[2:],strict=True):
                        require(k=="point_changes" or u==v,"sham changed "+k)
            if label in r.UNDO:
                prev,marks=blocks["IR"]
                require(w[0][2:]==prev[0][2:] and [v[2:] for v in t[:2]]==[v[2:] for v in marks[:2]],
                        "pre-restoration difference")
            blocks[label]=w,t
            out.append(x)
        require(sum(int(blocks[m][1][2][-1]) for m in ("undoI","undoR"))
                ==int(blocks["undoIR"][1][2][-1])==int(blocks["IR"][1][1][11]),"restored site totals")
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,nargs="?",default=HERE/"data")
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    rows=audit(args.root,args.archive)
    if args.save:
        r.s.save(args.root/"episodes.csv",rows)
    else:
        with tempfile.TemporaryDirectory() as work:
            fresh=Path(work)/"episodes.csv"
            r.s.save(fresh,rows)
            require(fresh.read_bytes()==(HERE/"data/episodes.csv").read_bytes(),"summary drift")
    for mode in r.ARMS:
        b=[v for v in rows if v["mode"]==mode]
        print(mode,sum(v["alive"]>0 for v in b),sum(v["overlap"]>0 for v in b),
              sum(v["births"] for v in b),sum(v["decisions"] for v in b))
