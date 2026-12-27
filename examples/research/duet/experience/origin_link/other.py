"""Apply exactly the same connection test to the three remaining successful origins."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import cohort, run, trace as t, triangle
from examples.research.duet.experience.opening import long_analysis
from examples.research.duet.experience.origin_link.trace import require,write

OTHERS=(4131529711,4131676389,4132619319)
FIELDS=tuple(4250000041+13417*i for i in range(8))
MODES=(("intact",-1,-1),("cut",0,1),("cut",1,2),("cut",0,2),
       ("triangle",-1,-1),("three",-1,-1))


def stage(cu,level,opening,alt):
    run.customize(cu,level,opening,alt)
    file=opening.parent/"origin_link/stress.cpp"
    src=file.read_text()
    def change(x,y):
        nonlocal src
        src=run.r.replace(file,src,x,y)
    change("constexpr unsigned selected=4130827752u;","unsigned selected;")
    change("std::cin>>offset>>stop","std::cin>>selected>>offset>>stop")
    change("    assert(best.n>0);","    // Fixed addresses even if no path is expressed.")
    change('        if (mode=="pair") return !chosen.member(j,i);',
           '        if (mode=="triangle") return i>2;')
    change("4230000001u+11939u*unsigned(index-1)","4250000041u+13417u*unsigned(index-1)")
    src=triangle.replace_region(src,'        future(*z,source,chosen,field_seed,"intact");',
        "    }\n    return std::cout.flush()","""        future(*z,source,chosen,field_seed,"intact");
        future(*z,source,chosen,field_seed,"cut",0,1);
        future(*z,source,chosen,field_seed,"cut",1,2);
        future(*z,source,chosen,field_seed,"cut",0,2);
        future(*z,source,chosen,field_seed,"triangle");
        future(*z,source,chosen,field_seed,"three");
""")
    file.write_text(src)


def launch(root):
    root.mkdir(parents=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        exe=run.r.build(tmp,source=run.HERE/"stress.cpp",customize=stage)
        for seed in OTHERS:
            p=root/str(seed)
            p.mkdir()
            with (p/"panel.csv").open("x",newline="") as out,(p/"counts.csv").open("x") as err:
                csv.writer(out,lineterminator="\n").writerow(run.HEADER)
                out.flush()
                print("i,j,k,source",file=err,flush=True)
                subprocess.run([exe,tmp/"prefix"],input=f"{seed} 0 9\n",stdout=out,stderr=err,
                               check=True,text=True)
            (p/"prefix.sha256").write_text(sha256((tmp/"prefix").read_bytes()).hexdigest()+"\n")
            print(seed,round(time.monotonic()-start,1),flush=True)


def reference(raw,path):
    agents=t.snapshot(zlib.decompress(raw.read_bytes()))
    counts=Counter()
    masks={key:[0,0] for key in MODES}
    for copies,_,_,_ in agents.values():
        g=t.express([t.Material(w,dict(zip(t.layout(w),v,strict=True)),{}) for w,v in copies])
        for triple in t.TRIPLES:
            counts[triple]+=t.present(g,triple)
        links={(j,i) for i in range(1,6) for j in range(i) if g.get(("edge",i,j),0)}
        for (m,x,y),v in masks.items():
            n=sum(i>2 for j,i in links) if m=="triangle" else int((x,y) in links)
            v[0]+=n>0
            v[1]+=n
    with path.open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==["i","j","k","source"] and
                [tuple(map(int,r)) for r in reader]==[(*k,counts[k]) for k in t.TRIPLES],
                "independent triple comparison")
    return masks


def histories(seed,path,original,masks):
    prefix=original[0][0]
    require((path/"prefix.sha256").read_text()==prefix+"\n","opening prefix changed")
    with (path/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==run.HEADER,"unexpected extra fields")
        require([next(reader,None) for _ in range(24)]==
                [[str(seed),"source","-1","-1","0","0",*r[1:]] for r in original[:24]],
                "changed initial trajectory")
        for field in (seed,*FIELDS):
            for m,u,v in MODES:
                block=[next(reader,[]) for _ in range(4)]
                ext=[str(field),m,str(u),str(v),*map(str,masks[m,u,v])]
                require(all(r[:6]==ext for r in block),"treatment identity or affected subset")
                branch=[[prefix,*r[6:]] for r in block]
                if field==seed and m=="intact":
                    require(original[24:]==branch,"changed original field")
                phase="short" if m=="three" else "hard"
                spec=[("source",i) for i in range(1,25)]+[(phase,i) for i in range(1,5)]
                tab=long_analysis.validate(seed,"S2400",original[:24]+branch,spec=spec)
                census=tab[phase,4]
                name=m+str(u)+str(v) if m=="cut" else m
                yield dict(seed=seed,field=field,original=int(field==seed),mode=name,affected=int(ext[4]),
                           removed=int(ext[5]),last=census["start"]+census["ticks"],
                           alive=int(census["active"]>0),end=census["active"],
                           births=sum(tab[phase,i]["births"] for i in range(1,5)))
        require(next(reader,None) is None,"trailing histories")


def analyze(panel,frames,root,out):
    base=cohort.inputs(panel)
    require([key for key,(_,pair,_) in base.items() if pair[1]["active"] and key!=cohort.SOURCE]==
            [(s,"S2400") for s in OTHERS],"expected remaining survivors")
    records=[]
    pairs=[]
    summary=[]
    for seed in OTHERS:
        k=(seed,"S2400")
        path=root/str(seed)
        masks=reference(frames/cohort.name(k)/"source.z",path/"counts.csv")
        runs=list(histories(seed,path,base[k][2],masks))
        records.extend(runs)
        for field in (seed,*FIELDS):
            v={r["mode"]:r["alive"] for r in runs if r["field"]==field}
            hit=v["intact"] and v["triangle"] and not any(v[k] for k in ("cut01","cut12","cut02"))
            pairs.append(dict(seed=seed,field=field,original=int(seed==field),**v,all_conditions=int(hit)))
        for k in ("cut01","cut12","cut02","triangle","three"):
            subset=[r for r in pairs if r["seed"]==seed and not r["original"]]
            summary.append(dict(seed=seed,mode=k,intact=sum(r["intact"] for r in subset),
                changed=sum(r[k] for r in subset),only_intact=sum(r["intact"]>r[k] for r in subset),
                only_changed=sum(r["intact"]<r[k] for r in subset),both=sum(r["intact"] and r[k] for r in subset),
                neither=sum(not(r["intact"] or r[k]) for r in subset)))
    out.mkdir(parents=True)
    write(out/"cases.csv",records)
    write(out/"fields.csv",pairs)
    write(out/"discordance.csv",summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--panel",type=Path)
    cli.add_argument("--cases",type=Path)
    args=cli.parse_args()
    if bool(args.panel)!=bool(args.cases):
        cli.error("--panel and --cases must be specified together")
    launch(args.out)
    if args.panel:
        analyze(args.panel,args.cases,args.out,args.out/"res")
