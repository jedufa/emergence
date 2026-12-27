"""Exchange the intervals used by two classes of outputs in the two forecast errors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.filters import fields
from examples.research.duet.experience.opening import follow, long_analysis, run
from examples.research.duet.experience.origin_link import motors, validation
from examples.research.duet.experience.origin_link.trace import require, write

RANKS={7:4082144908,8:4081451447}
MODES={0:"intact",4:"CA_to_CB",1:"CB_to_CA"}
HEADER=["field","mask","prior","curvature","two_step","other","exposed",
        "source_sha256",*follow.HEADER]


def customize(cu,level,opening,alt):
    # Reuse the classifier, the hybrid scoring hook and the true-history update.
    # All substitutions occur only in this build's temporary source tree.
    motors.customize(cu,level,opening,alt)
    path=opening/"long.cpp"
    text=run.replace(path,path.read_text(),"    m.emit();","""    if constexpr (requires { w.exposed; }) std::cout<<w.exposed<<',';
    else std::cout<<0<<',';
    m.emit();""")
    path.write_text(text)
    path=opening.parent/"origin_link/motors.cpp"
    src=path.read_text()
    def change(before,after):
        nonlocal src
        src=run.replace(path,src,before,after)
    change("    int selected;","    int selected;\n    mutable long exposed{};")
    change("        h.replay(net,limit,other,128,3,h.back(2));","""        ++exposed;
        // A, B and C are the newest, second and third balances.
        if (selected==4) h.replay(net,limit,other,128,1,h.back(2));
        else {
            assert(selected==1);
            h.replay(net,limit,other,128,2,h.back(1));
        }""")
    change("argc!=2","argc!=3")
    change("    source.pool=false;","""    source.pool=false;
    assert(z->w.header()[kNextAbsoluteTick]==57600 && z->live());
    auto* out=std::fopen(argv[2],"wbx");
    assert(out);
    boundary(*z,out,out);
    if (std::fclose(out)) return 4;""")
    change("4280000031u,4280012060u",",".join(f"{key}u" for key in fields.FIELDS))
    change("for (int mask:{0,1,2,4,6,7,8,15})","for (int mask:{0,4,1})")
    change("            std::cout<<f<<','<<mask<<',';","""            w.exposed=0;
            std::cout<<f<<','<<mask<<',';""")
    path.write_text(src)


def independent(cu,level,opening,alt):
    require(alt,"alternate host expected")
    customize(cu,level,opening,alt)
    path=opening.parent/"origin_link/motors.cpp"
    src=path.read_text()
    start=src.index("    int classify(")
    stop=src.index("\n};",start)
    path.write_text(src[:start]+Path(__file__).with_name("independent.hpp").read_text()+src[stop:])


def launch(root,jobs,alternate=False):
    require(jobs>0,"invalid job count")
    root.mkdir(parents=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        tmp=Path(work)
        exe=run.build(tmp,"alt" if alternate else "main",source=motors.run.HERE/"motors.cpp",
                      customize=independent if alternate else customize)
        def one(seed):
            prefix,source=tmp/str(seed),tmp/f"{seed}.source"
            lines=[]
            with subprocess.Popen([exe,prefix,source],stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE,text=True) as p:
                p.stdin.write(f"{seed}\n")
                p.stdin.close()
                for row in csv.reader(p.stdout):
                    lines.append(row)
                    if len(lines)%12==0:
                        print(seed,len(lines),round(time.monotonic()-start,1),flush=True)
                require(p.wait()==0,"exchange failed")
            require(len(lines)==24+4*len(MODES)*(1+len(fields.FIELDS)),"incomplete run")
            head=[sha256(path.read_bytes()).hexdigest() for path in (source,prefix)]
            return [[*row[:7],*head,*row[7:]] for row in lines]
        with (root/"panel.csv").open("x",newline="") as out:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(HEADER)
            for block in pool.map(one,RANKS.values()):
                writer.writerows(block)
                out.flush()


def controls(root):
    """Match fixed ranks, source snapshots, earlier intact controls and classifiers."""
    directory=root.parent/"fields"
    archive=root.parent.parent/"origin_link/forecast/snapshots"
    observed={}
    with (directory/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==fields.HEADER,"unexpected fields header")
        for case,base,digest in fields.reference(directory):
            block=[next(reader,[]) for _ in range(len(base)+len(fields.EXTRA))]
            rank,seed=case["rank"],case["seed"]
            if rank not in RANKS:
                continue
            require(RANKS[rank]==seed,"forecast ranking changed")
            list(fields.histories(iter(block),case,base,digest))
            census=motors.census(archive/f"{seed}.source.z")
            previous={seed:base[-4:]}
            for i,key in enumerate(fields.FIELDS):
                start=len(base)+8*i
                previous[key]=[row[2:] for row in block[start:start+4]]
            observed[rank]=(case,base[:24],digest,census,previous)
        require(next(reader,None) is None and observed.keys()==RANKS.keys(),"fields coverage")
    return observed


def checks(mode,table,exposures):
    """One intervention and the same population's unmodified challenge."""
    total=changed=first=0
    phase="third" if mode else "hard"
    for i,exposed in enumerate(exposures,1):
        q=table[phase,i]
        require(q["altered"]<=exposed<=q["decisions"] and (mode or not exposed),
                "exposure or changed score count")
        total+=exposed
        changed+=q["altered"]
        if any(q[k]!=table["hard",i][k] for k in q if k not in long_analysis.AUDITS):
            require(changed,"divergence before score change")
            first=first or i
    last=table[phase,4]
    def add(k):
        return sum(table[phase,i][k] for i in range(1,5))
    return dict(exposed=total,changed=changed,first_different=first,decisions=add("decisions"),
                births=add("births"),ticks=add("ticks"),last=last["start"]+last["ticks"],
                alive=int(last["active"]>0),end=last["active"])


def analyze(root,out):
    expected=controls(root)
    episodes=[]
    with (root/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==HEADER,"unexpected panel header")
        for rank,seed in RANKS.items():
            case,base,digest,census,previous=expected[rank]
            opening=[[str(seed),"-1","0","0","0","0","0",digest,*r] for r in base]
            require([next(reader,None) for _ in opening]==opening,"opening or source digest")
            for key,prior in previous.items():
                for mode,name in MODES.items():
                    block=[next(reader,[]) for _ in range(4)]
                    require(all(len(r)==len(HEADER) and r[:6]==list(map(str,[key,mode,*census]))
                                and r[7]==digest for r in block),"field, source or classification")
                    branch=[r[8:] for r in block]
                    if not mode:
                        require(branch==prior,"intact replay mismatch")
                    spec=follow.SOLO+([("third",i) for i in range(1,5)] if mode else [])
                    table=long_analysis.validate(seed,validation.ARM,base+prior+(branch if mode else []),
                                                spec=spec)
                    q=checks(mode,table,[int(r[6]) for r in block])
                    episodes.append(dict(rank=rank,seed=seed,field=key,original=int(seed==key),
                        treatment=name,carriers=case["carriers"],prior=census[0],curvature=census[1],
                        two_step=census[2],other=census[3],**q))
        require(next(reader,None) is None,"trailing histories")
    summary=[]
    for rank,seed in RANKS.items():
        for name in MODES.values():
            old,*new=[r for r in episodes if r["rank"]==rank and r["treatment"]==name]
            require(old["original"] and len(new)==len(fields.FIELDS),"incomplete fields")
            summary.append(dict(rank=rank,seed=seed,treatment=name,original_end=old["end"],
                         original_changed=old["changed"],extra_fields=len(new),
                         survived=sum(r["alive"] for r in new),active=sum(r["changed"]>0 for r in new),
                         exposed=sum(r["exposed"] for r in new),changed=sum(r["changed"] for r in new),
                         min_ticks=min(r["ticks"] for r in new),max_ticks=max(r["ticks"] for r in new),
                         min_end=min(r["end"] for r in new),max_end=max(r["end"] for r in new)))
    out.mkdir(parents=True)
    write(out/"episodes.csv",episodes)
    write(out/"summary.csv",summary)


def verify(root):
    root=Path(root)
    with tempfile.TemporaryDirectory() as work:
        result=Path(work)/"res"
        analyze(root,result)
        stored=root/"res"
        require({p.name for p in root.iterdir()}=={"res","panel.csv"} and
                {p.name for p in stored.iterdir()}=={"episodes.csv","summary.csv"},"unexpected files")
        for path in result.iterdir():
            require(path.read_bytes()==(stored/path.name).read_bytes(),"changed exchange "+path.name)


def crosscheck(root,jobs=1):
    verify(root)
    with tempfile.TemporaryDirectory() as work:
        other=Path(work)/"exchange"
        launch(other,jobs,alternate=True)
        require((other/"panel.csv").read_bytes()==(root/"panel.csv").read_bytes(),
                "alternate score calculation disagrees")
    print("Independent classification and alternate score deltas matched every recorded row.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="exchange directory under filters")
    cli.add_argument("--jobs",type=int,default=2)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--cross-check",action="store_true")
    args=cli.parse_args()
    if args.cross_check:
        crosscheck(args.root,args.jobs)
    elif args.verify:
        verify(args.root)
    else:
        launch(args.root,args.jobs)
        analyze(args.root,args.root/"res")
    print("Verified 18 intact continuations and 36 exchanges across two origins.")
