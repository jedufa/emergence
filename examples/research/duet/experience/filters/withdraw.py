"""Stop both scoring changes after the first challenge window without restoring a state."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.filters import joint, vote
from examples.research.duet.experience.opening import follow, long_analysis, run
from examples.research.duet.experience.origin_link.trace import require,write

MODES=(4,5)


def customize(cu,level,opening,alt):
    joint.customize(cu,level,opening,alt)
    path=opening.parent/"filters/vote.cpp"
    src=run.replace(path,path.read_text(),"for (int mode=0;mode<6;++mode)",
                    "for (int mode:{4,5})")
    anchor="        const bool interval=mode>=3;"
    path.write_text(run.replace(path,src,anchor,"""        // At this point the header counts completed ticks.
        if (field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick]>=61200u) {
            int ordinary[kActions];
            z.net[j].scores(z.net[j].h.data(),z.env.gain,ordinary);
            assert(std::equal(ordinary,ordinary+kActions,dest) && stats.altered==0);
            return;
        }
"""+anchor))


def launch(root):
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        exe=run.build(tmp,source=vote.HERE/"vote.cpp",customize=customize)
        prefix,source=tmp/"prefix",tmp/"source"
        result=subprocess.run([exe,prefix,source],input=f"{joint.SEED}\n",text=True,
                              stdout=subprocess.PIPE,check=True)
        head=[sha256(path.read_bytes()).hexdigest() for path in (source,prefix)]
        rows=[[*r[:9],*head,*r[9:]] for r in csv.reader(result.stdout.splitlines())]
        require(len(rows)==24+4*len(MODES)*len(joint.KEYS),"withdrawal run length")
        root.mkdir(parents=True)
        with (root/"panel.csv").open("x",newline="") as out:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(vote.HEADER)
            writer.writerows(rows)


def outcome(base,block,key,mode):
    require(all(len(r)==len(vote.HEADER) and r[:2]==[str(key),str(mode)] for r in block),
            "field or joint treatment mismatch")
    rows=[r[len(vote.META):] for r in base+block]
    spec=follow.SPEC[:24]+[("third",i) for i in range(1,5)]
    table=long_analysis.validate(joint.SEED,"S2400",rows,spec=spec)
    windows=[table["third",i] for i in range(1,5)]
    totals={k:sum(r[k] for r in windows) for k in ("births","ticks","altered","decisions")}
    end=windows[-1]["active"]
    return dict(**totals,end=end,alive=int(end>0),failure_at=None if end else 57600+totals["ticks"],
                at_release=windows[0]["active"],after_ticks=sum(r["ticks"] for r in windows[1:]),
                after_births=sum(r["births"] for r in windows[1:]),
                after_changed=sum(r["altered"] for r in windows[1:]))


def paired(base,reference,block,key,mode):
    require(reference[0]==block[0],"first challenge window changed")
    require(all(r[:6]==s[:6] and r[9:11]==s[9:11] and r[6:9]==["0"]*3
                for r,s in zip(block[1:],reference[1:],strict=True)),"late intervention")
    old=outcome(base,reference,key,mode)
    new=outcome(base,block,key,mode)
    require(not new["after_changed"] and old["at_release"]==new["at_release"],"late scores")
    require(new["at_release"] or reference==block,"different pre-release extinction")
    return dict(seed=joint.SEED,field=key,original=int(key==joint.SEED),companion=vote.MODES[mode%3],
                **{"continuous_"+k:v for k,v in old.items()},**new)


def analyze(root,out):
    with (root.parent/"joint/panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==vote.HEADER,"joint controls")
        control=list(reader)
    require(len(control)==24+24*len(joint.KEYS),"continuous control size")
    base=control[:24]
    records=[]
    with (root/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==vote.HEADER,"withdrawal header")
        require([next(reader,None) for _ in base]==base,"different initial population")
        for i,key in enumerate(joint.KEYS):
            for mode in MODES:
                first=24+24*i+4*mode
                ref=control[first:first+4]
                block=[next(reader,[]) for _ in range(4)]
                records.append(paired(base,ref,block,key,mode))
        require(next(reader,None) is None,"trailing withdrawal rows")
    groups=[]
    for mode in MODES:
        label=vote.MODES[mode%3]
        rows=[r for r in records if r["companion"]==label]
        groups.append(dict(companion=label,fields=len(rows),reach=sum(r["at_release"]>0 for r in rows),
            continued=sum(r["continuous_alive"] for r in rows),
            temporary=sum(r["alive"] for r in rows),
            both=sum(r["alive"] and r["continuous_alive"] for r in rows),
            births=sum(r["births"] for r in rows),later_births=sum(r["after_births"] for r in rows),
            later_changed=sum(r["after_changed"] for r in rows)))
    out.mkdir(parents=True)
    write(out/"episodes.csv",records)
    write(out/"groups.csv",groups)


def verify(root):
    with tempfile.TemporaryDirectory() as work:
        result=Path(work)/"res"
        analyze(root,result)
        stored=root/"res"
        require({p.name for p in result.iterdir()}=={p.name for p in stored.iterdir()},"withdrawal tables")
        for path in result.iterdir():
            require(path.read_bytes()==(stored/path.name).read_bytes(),"changed withdrawal "+path.name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="withdraw directory beside joint")
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify(args.root)
    else:
        launch(args.root)
        analyze(args.root,args.root/"res")
