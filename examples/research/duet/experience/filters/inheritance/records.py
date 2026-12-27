"""Common validation of unedited, split and newborn experiments."""
from hashlib import sha256
import csv
from pathlib import Path
from examples.research.duet.experience.filters.inheritance import post,run as r,screen as s
from examples.research.duet.experience.opening import follow,long_analysis
from examples.research.duet.experience.origin_link.trace import require

HERE=Path(__file__).resolve().parent


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def baseline():
    return {(int(x["field"]),x["arm"]):x for x in read(HERE/"data/unedited.csv")}


def check_control(result,old):
    for k in old:
        if k!="arm":
            require(str(result[k])==str(old[k]),"changed control column "+k)


def results(root,fields,modes,logs):
    dev=post.a.read(HERE/"data/development.csv",follow.HEADER)
    folders=sorted((d for d in root.iterdir() if d.name.isnumeric()),key=lambda d:int(d.name))
    require(folders,"no input")
    for ix,d in enumerate(folders):
        require(sha256((d/"source").read_bytes()).hexdigest()==s.SOURCE and
                sha256((d/"prefix").read_bytes()).hexdigest()==r.PREFIX,"history identity")
        w=iter(csv.reader((d/"windows").read_text().splitlines()))
        log=iter(csv.reader((d/"log").read_text().splitlines())) if logs else iter(())
        require([[r.PREFIX,*next(w)] for j in range(24)]==dev,"development")
        for key in fields[ix::len(folders)]:
            for m,arm in enumerate(modes):
                rows=[[r.PREFIX,*next(w)] for j in range(4)]
                phase="third" if arm in ("isolated_third","varied_third") else "hard"
                spec=follow.SOLO[:24]+[(phase,i) for i in range(1,5)]
                table=long_analysis.validate(s.SEED,"S2400",dev+rows,spec=spec)
                xs=[table[phase,i] for i in range(1,5)]
                v=xs[-1]
                end=v["start"]+v["ticks"]
                res=dict(field=key,arm=arm,end_tick=end,live=v["active"])
                for name in ("decisions","births","altered","point_changes","up_attempts","down_attempts"):
                    res[name]=sum(x[name] for x in xs)
                require(arm in ("isolated_third","varied_third") or not res["altered"],"scoring intervention")
                p=d/f"{key}.{m}"
                require(not v["active"] or p.is_file(),"missing survivor")
                snap=post.frame(p,v["active"],end)[0] if p.is_file() else {}
                for k in ("older","curve","gap","rise","fall","gap_rise","sha256"):
                    res[k]=snap.get(k,0 if k!="sha256" else "")
                res["windows"]=sha256("".join(",".join(row)+"\n" for row in rows).encode()).hexdigest()
                traces=[]
                if logs:
                    for part in range(1,5):
                        line=next(log)
                        require(line[:3]==[str(key),str(m),str(part)],"trace identity")
                        traces.append(line[3:])
                yield res,rows,xs,traces
        require(next(w,None) is None and next(log,None) is None,"trailing observations")


def ordered(rows,keys,modes):
    indexed={(v["field"],v["arm"]):v for v in rows}
    require(len(indexed)==len(rows)==len(keys)*len(modes),"incomplete panel")
    return [indexed[k,m] for k in keys for m in modes]


def validate(rows,keys,modes):
    require([(int(x["field"]),x["arm"]) for x in rows]==[(k,m) for k in keys for m in modes],
            "panel order")
    for x in rows:
        live=int(x["live"])
        require(0<=live<=512 and (not live or int(x["end_tick"])==72000) and len(x["windows"])==64
                and 0<=int(x["births"])*2<=int(x["decisions"])<=512*(int(x["end_tick"])-57600)
                and (x["arm"] in ("isolated_third","varied_third") or not int(x["altered"])) and all(0<=int(x[k])<=live for k in
                ("older","curve","gap","rise","fall","gap_rise")),"invalid trajectory")
        if x["arm"] in ("frozen","isolated","isolated_third","native_only"):
            require(not any(int(x[k]) for k in ("up_attempts","down_attempts","point_changes")),
                    "unexpected memory mutation")
