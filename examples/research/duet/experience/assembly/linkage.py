"""Separate the effects of assortment within policy and trait loci."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.assembly import run as r, analyze as a

from examples.research.duet.experience.upkeep.analyze import write

require = a.require
SEEDS = [4200000021 + 10949*i for i in range(256)]
CHECKS = SEEDS[::32]
ARMS = ("whole","split","weights","bodies","mix")
PAIRS = (("mix","whole"),("split","whole"),("weights","split"),
         ("mix","bodies"),("bodies","split"),("mix","weights"))
SIDES = ("lead","other")
CHOICES = ("00","01","10","11")
EVENT = ["child"] + [side+"_"+field for side in SIDES
                     for field in ("id","born","site","energy","source_a","source_b","matches",*CHOICES)]
HEADER = [*r.HEADER[:2],*EVENT,*r.HEADER[2:]]


def customize(cu,alt):
    text = cu.read_text()
    before = """        for (int slot = 0; slot < kCapacity; ++slot) {
            int action = 0;
            std::uint16_t target = position[slot];"""
    text = r.screen.replace(cu,text,before,"        linkage::capture(row,tick);\n"+before)
    flags = ["-DASSEMBLY_LINKAGE"]
    if alt:
        # Keep ordinary blocks. Reassemble the chosen classes after kernel
        # inheritance but before a newborn can act. See linkage.hpp.
        flags.append("-DALTERNATE_LINKAGE")
    else:
        text = r.screen.replace(cu,text,"(capability_mask & kWholeCopy) ? 0 : block",
                                "(capability_mask & kWholeCopy) ? 0 : linkage::address(block)")
    cu.write_text(text)
    return flags


def projected(row):
    return [*row[:2],*row[2+len(EVENT):]]


def check_choices(name,last,step,final,v):
    """Check one pair against the ordinary birth chronology and the torus."""
    require(min(v.values())>=0 and bool(v["child"])==bool(step),"missing ordinary decision")
    if not step:
        require(not any(v.values()),"orphaned ordinary decision")
        return 0,0
    require(last<v["lead_id"]<v["other_id"]<v["child"]<=final,"parent cohort")
    ax,ay = v["lead_site"]%32,v["lead_site"]//32
    bx,by = v["other_site"]%32,v["other_site"]//32
    require((ax==bx and abs(ay-by) in (1,31)) or
            (ay==by and abs(ax-bx) in (1,31)), "ordinary parents not adjacent")
    no_copy,no_rest = 0,0
    for side in SIDES:
        f = lambda k:v[side+"_"+k]
        require(2400<f("born")<step and 60<=f("energy")<=32767 and f("site")<1024 and
                0<f("source_a")<f("source_b")<f("id") and f("source_a")<=last, "progenitor order")
        choices = [f(k) for k in CHOICES]
        mask = f("matches")
        require(mask<16 and (mask or name in ("weights","mix")) and
                all(x<=6 and (not (mask & (1<<i)) or x==0) for i,x in enumerate(choices)),
                "impossible counterfactual action")
        no_copy+=not mask
        no_rest+=all(choices)
    require(v["lead_born"]<=v["other_born"],"child IDs reversed")
    return no_copy,no_rest


def validate(seed,name,raw):
    require(len(raw)==2 and all(len(row)==len(HEADER) and row[0]==name for row in raw),
            "linkage row order")
    rows=[projected(row) for row in raw]
    # The three intermediate rules share the no-edit validation of mix.
    alias = name if name=="whole" else "mix"
    summary = a.validate(seed,alias,[[alias,*row[1:]] for row in rows])
    summary["rule"] = name
    require(name in ("weights","mix") or not summary["mosaic"], "policy cannot be mosaic")
    require(not any(map(int,raw[0][2:2+len(EVENT)])),"probe before closure")
    v=dict(zip(EVENT,map(int,raw[1][2:2+len(EVENT)]),strict=True))
    last=256+summary["births"]
    m,n=check_choices(name,last,summary["first_closed"],last+summary["later_births"],v)
    return dict(**summary,**v,missing_copy=m,missing_rest=n)


def read(path):
    cases,controls,prior = {},[],[]
    with path.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==HEADER,"linkage header")
        for seed in SEEDS:
            first = set()
            for name in ARMS:
                rows = [next(reader,[]) for _ in range(2)]
                cases[seed,name]=validate(seed,name,rows)
                first.add(tuple(rows[0][HEADER.index("rich"):HEADER.index("first_gathers")+1]))
                if seed in CHECKS:
                    controls.extend(rows)
                    if name in ("whole","mix"):
                        prior.extend(projected(row) for row in rows)
            require(len(first)==1,"initial opportunity changed")
        require(next(reader,None) is None,"trailing linkage rows")
    return cases,controls,prior


def probes(cases):
    for name in ARMS:
        worlds = [v for (k,arm),v in cases.items() if arm==name]
        observed = [v for v in worlds if v["child"]]
        impossible = [v for v in observed if v["missing_rest"]]
        first = next((v["seed"] for v in impossible),0)
        yield dict(rule=name,n=len(worlds),observed=len(observed),absent=len(worlds)-len(observed),
                   no_exact_copy=sum(v["missing_copy"] for v in observed),
                   parents_without_rest=sum(v["missing_rest"] for v in observed),
                   pairs_without_rest=len(impossible),both_without_rest=sum(v["missing_rest"]==2 for v in impossible),
                   survived_without_rest=sum(v["alive4800"]>0 for v in impossible),first_seed=first)


def analyze(root,out):
    cases,controls,prior=read(root/"panel.csv")
    out.mkdir(parents=True)
    write(out/"origins.csv",cases.values())
    write(out/"totals.csv",a.totals(cases,ARMS))
    write(out/"effects.csv",a.effects(cases,SEEDS,PAIRS))
    write(out/"probes.csv",probes(cases))
    return controls,prior


def verify(root):
    root=Path(root)
    with tempfile.TemporaryDirectory() as work:
        out=Path(work)/"tables"
        controls,prior=analyze(root,out)
        for f in out.iterdir():
            require(f.read_bytes()==(root/"res"/f.name).read_bytes(),"changed "+f.name)
        for file,header,rows in (("alt",HEADER,controls),("base",r.HEADER,prior)):
            with (root/(file+".csv")).open(newline="") as src:
                require(list(csv.reader(src))==[header,*rows],"changed "+file+" controls")
    print("Verified 256 origins, 1,280 histories, 12 tests, all probes and 56 replay controls.")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--one",type=int,choices=range(len(SEEDS)),metavar="INDEX")
    group.add_argument("--checks",action="store_true")
    group.add_argument("--verify",action="store_true")
    group.add_argument("--analyze",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify(args.out)
    elif args.analyze:
        analyze(args.out,args.out/"res")
    elif args.checks:
        args.out.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory() as work:
            exe=r.build(Path(work))
            r.write(exe,args.out/"base.csv",CHECKS,("whole","mix"))
        with tempfile.TemporaryDirectory() as work:
            exe=r.build(Path(work),True,customize=customize)
            r.write(exe,args.out/"alt.csv",CHECKS,ARMS,EVENT)
    else:
        args.out.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory() as work:
            exe=r.build(Path(work),customize=customize)
            if args.one is not None:
                r.write(exe,args.out/("one-"+str(args.one)+".csv"),[SEEDS[args.one]],ARMS,EVENT)
            else:
                r.write(exe,args.out/"panel.csv",SEEDS,ARMS,EVENT)


if __name__=="__main__":
    main()
