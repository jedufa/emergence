"""Cross interval and companion interventions on the rank-seven population only."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.filters import exchange, fields, vote
from examples.research.duet.experience.opening import follow, long_analysis, run
from examples.research.duet.experience.origin_link.trace import require,write

SEED=vote.RANKS[7]
KEYS=(SEED,*fields.FIELDS)


def customize(cu,level,opening,alt):
    # Modes 0/1/2 preserve the vote study exactly. Add three more with C-A changed
    # to C-B regardless of whether a recent-change output is also present.
    vote.customize(cu,level,opening,alt)
    path=opening.parent/"filters/vote.cpp"
    src=path.read_text()
    def change(old,new):
        nonlocal src
        src=run.replace(path,src,old,new)

    change("bool joint[kCapacity]{};","bool joint[kCapacity]{},carrier[kCapacity]{};")
    change("        joint[j]=(flags&gap)", "        carrier[j]=bool(flags&gap);\n        joint[j]=(flags&gap)")
    change("        if (!joint[j] || h.age<3) return;","""        const bool interval=mode>=3;
        const int companion=mode%3;
        if (!(interval ? carrier[j] : joint[j]) || h.age<3) return;""")
    change("if (mode==neutral_vote) h.replay", "if (interval || companion==neutral_vote) h.replay")
    change("""            if (labels[j][i]&(rise|fall)) {
                ++targets;
                if (mode==neutral_vote) residual+=values[i]!=0;
                else values[i]=mode==reverse_vote ? -factual : factual;""",
           """            const bool replace_gap=interval && labels[j][i]==gap;
            const bool recent=(labels[j][i]&(rise|fall)) && (!interval || companion!=intact_vote);
            if (replace_gap || recent) {
                ++targets;
                if (recent) {
                    if (companion==neutral_vote) residual+=values[i]!=0;
                    else values[i]=companion==reverse_vote ? -factual : factual;
                }""")
    change("for (auto mode:{intact_vote,neutral_vote,reverse_vote})","for (int mode=0;mode<6;++mode)")
    path.write_text(src)


def launch(root):
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        exe=run.build(tmp,source=vote.HERE/"vote.cpp",customize=customize)
        prefix,source=tmp/"prefix",tmp/"source"
        result=subprocess.run([exe,prefix,source],input=f"{SEED}\n",text=True,
                              stdout=subprocess.PIPE,check=True)
        head=[sha256(path.read_bytes()).hexdigest() for path in (source,prefix)]
        rows=[[*r[:9],*head,*r[9:]] for r in csv.reader(result.stdout.splitlines())]
        require(len(rows)==24+4*6*len(KEYS),"joint run length")
        root.mkdir(parents=True)
        with (root/"panel.csv").open("x",newline="") as out:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(vote.HEADER)
            writer.writerows(rows)


def overlap(root):
    # The complete earlier panels have their own verifiers. Check the original
    # census, source digests and each overlapping row again here.
    rank,seed,base,digest,counts,intact=next(r for r in vote.controls(root) if r[0]==7)
    require(seed==SEED,"rank mismatch")
    with (root.parent/"vote/panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==vote.HEADER,"vote header")
        panel=[r for r in reader if int(r[vote.HEADER.index("seed")])==seed]
    rows=iter(panel)
    list(vote.episodes(rows,rank,seed,base,digest,counts,intact))
    require(next(rows,None) is None,"trailing vote records")
    with (root.parent/"exchange/panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==exchange.HEADER,"interval header")
        interval=[r for r in reader if int(r[exchange.HEADER.index("seed")])==seed and r[1]=="4"]
    require(len(interval)==4*len(KEYS),"interval controls")
    return base,digest,counts,panel,interval


def analyze(root,out):
    base,digest,counts,panel,interval=overlap(root)
    results=[]
    with (root/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==vote.HEADER,"joint header")
        require([next(reader,None) for _ in base]==panel[:24],"different source")
        for index,key in enumerate(KEYS):
            intact=None
            for mode in range(6):
                block=[next(reader,[]) for _ in range(4)]
                require(all(len(r)==len(vote.HEADER) and
                            r[:6]==list(map(str,[key,mode,*counts])) and r[9]==digest
                            for r in block),"joint branch identity")
                if mode<3:
                    start=24+12*index+4*mode
                    require(block==panel[start:start+4],"isolated companion mismatch")
                if mode==3:
                    old=interval[index*4:index*4+4]
                    require(all(r[0]==s[0] and r[6]==s[6] and r[9:]==s[7:]
                                for r,s in zip(block,old,strict=True)),"isolated interval mismatch")
                phase="third" if mode else "hard"
                spec=follow.SPEC[:24]+[(phase,i) for i in range(1,5)]
                table=long_analysis.validate(seed=SEED,name="S2400",
                    rows=base+[r[len(vote.META):] for r in block],spec=spec)
                if not mode:
                    intact=table
                else:
                    fields.compare({**intact,**table})
                exposed=targets=residual=0
                for i,row in enumerate(block,1):
                    v=table[phase,i]
                    e,t,z=map(int,row[6:9])
                    require(0<=v["altered"]<=e<=v["decisions"] and e<=t<=6*e and
                            0<=z<=t and (mode%3==1 or not z),"exposure accounting")
                    exposed+=e
                    targets+=t
                    residual+=z
                end=table[phase,4]["active"]
                totals={k:sum(table[phase,i][k] for i in range(1,5))
                        for k in ("ticks","decisions","births","altered")}
                results.append(dict(seed=SEED,field=key,original=int(key==SEED),
                    interval=int(mode>=3),companion=vote.MODES[mode%3],exposed=exposed,
                    targets=targets,residual=residual,**totals,end=end,alive=int(end>0),
                    failure_at=None if end else 57600+totals["ticks"]))
        require(next(reader,None) is None,"unexpected extra branches")
    groups=[]
    for mode in range(6):
        group=results[mode::6]
        groups.append(dict(interval=mode//3,companion=vote.MODES[mode%3],
            original=group[0]["alive"],other=sum(r["alive"] for r in group[1:]),
            **{k:sum(r[k] for r in group) for k in
               ("ticks","decisions","births","exposed","targets","residual","altered")}))
    out.mkdir(parents=True)
    write(out/"episodes.csv",results)
    write(out/"groups.csv",groups)


def verify(root):
    with tempfile.TemporaryDirectory() as work:
        result=Path(work)/"res"
        analyze(root,result)
        stored=root/"res"
        require({p.name for p in result.iterdir()}=={p.name for p in stored.iterdir()},"joint tables")
        for path in result.iterdir():
            require(path.read_bytes()==(stored/path.name).read_bytes(),"changed joint "+path.name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="joint directory beside vote, exchange and fields")
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify(args.root)
    else:
        launch(args.root)
        analyze(args.root,args.root/"res")
