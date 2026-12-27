"""Separate the effects of assortment within policy and trait loci."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.assembly import run as r, analyze as a

from examples.research.duet.experience.upkeep.analyze import exact, write

require = a.require
SEEDS = [4200000021 + 10949*i for i in range(256)]
CHECKS = SEEDS[::32]
ARMS = ("whole","split","weights","bodies","mix","before","after")
PAIRS = (("mix","whole"),("split","whole"),("weights","split"),
         ("mix","bodies"),("bodies","split"),("mix","weights"))
SIDES = ("lead","other")
CHOICES = ("00","01","10","11")
INPUTS = ("health","food","wdl","jungle","impact","pending","scent","waste","age","north","east","terrain")
EVENT = ["child"] + [side+"_"+field for side in SIDES
                     for field in ("id","born","site","energy","source_a","source_b","matches",*CHOICES,*INPUTS)]
COPIES = [side+"_copies" for side in SIDES]
PROOF = EVENT + COPIES
HEADER = [*r.HEADER[:2],*PROOF,*r.HEADER[2:]]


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
    return [*row[:2],*row[2+len(PROOF):]]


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
        require(mask<16 and (mask or name in ("weights","mix","after")) and
                all(x<=6 and (not (mask & (1<<i)) or x==0) for i,x in enumerate(choices)),
                "impossible counterfactual action")
        no_copy+=not mask
        no_rest+=all(choices)
    require(v["lead_born"]<=v["other_born"],"child IDs reversed")
    return no_copy,no_rest


def score(genes,features):
    # The native expression rule truncates the signed midpoint toward zero.
    coeff = [s//2 if s>=0 else -((-s)//2) for s in map(sum,zip(*genes))]
    return [sum(x*coeff[7*i+k] for i,x in enumerate(features)) for k in range(7)]


def rescore(v,step,side):
    f = lambda k:v[side+"_"+k]
    text=f("copies")
    require(len(text)==673 and text[0]=="w" and set(text[1:])<=set("01234"),"incomplete policy")
    strands = [[int(x)-2 for x in text[i:i+112]] for i in range(1,len(text),112)]
    require(not any(any(g[98:105]) for g in strands),"clock allele")
    for a in range(2):
        for i in range(0,112,8):
            require(strands[a][i:i+8] in [p[i:i+8] for p in strands[2+2*a:4+2*a]],"wrong policy block")
    require(f("north")<=1 and f("east")<=1 and f("age")==step-1-f("born") and
            0<f("health")<=32767 and max(f(k) for k in INPUTS)<=65535,"decision inputs")
    features=[32,f("energy")//8-16,f("health")//4-16,f("food")//4-16,
              f("wdl")*8-16,f("jungle")-16,f("impact")//4-16,f("pending")//4-16,
              f("scent")//4-16,f("waste")//4-16,f("age")//8-16,-16 if f("north") else 16,
              -16 if f("east") else 16,16 if f("id")%2 else -16,16 if (step-1)%2 else -16,
              f("food")-f("impact")-8*f("terrain")]
    features = [min(127,max(-127,x)) for x in features]
    choices = {"received":strands[:2]}
    matches=0
    for i,k in enumerate(CHOICES):
        choices[k]=[strands[2+i//2],strands[4+i%2]]
        matches |= int(choices[k]==strands[:2])<<i
    require(matches==f("matches"),"copy mask")
    scores={}
    for k,g in choices.items():
        scores[k]=score(g,features)
        require(scores[k].index(max(scores[k]))==(0 if k=="received" else f(k)),"score mismatch")
    return scores


def validate(seed,name,raw):
    require(len(raw)==2 and all(len(row)==len(HEADER) and row[0]==name for row in raw),
            "linkage row order")
    rows=[projected(row) for row in raw]
    # The three intermediate rules share the no-edit validation of mix.
    alias = name if name=="whole" else "mix"
    summary = a.validate(seed,alias,[[alias,*row[1:]] for row in rows])
    summary["rule"] = name
    for i,row in enumerate(rows,1):
        if name not in ("weights","mix","before" if i==1 else "after"):
            require(row[r.HEADER.index("mosaic")]=="0", "policy cannot be mosaic")
    require(all(k=="0" for k in raw[0][2:2+len(PROOF)]),"probe before closure")
    v=dict(zip(EVENT,map(int,raw[1][2:2+len(EVENT)]),strict=True))
    last=256+summary["births"]
    m,n=check_choices(name,last,summary["first_closed"],last+summary["later_births"],v)
    v.update(zip(COPIES,raw[1][2+len(EVENT):2+len(PROOF)],strict=True))
    for side in SIDES:
        if v["child"]:
            rescore(v,summary["first_closed"],side)
        else:
            require(v[side+"_copies"]=="0","orphaned policy")
    return dict(**summary,**v,missing_copy=m,missing_rest=n)


def read(path):
    cases,controls,prior = {},[],[]
    with path.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==HEADER,"linkage header")
        for seed in SEEDS:
            first = set()
            opening = {}
            for name in ARMS:
                rows = [next(reader,[]) for _ in range(2)]
                cases[seed,name]=validate(seed,name,rows)
                opening[name]=rows[0][1:]
                first.add(tuple(rows[0][HEADER.index("rich"):HEADER.index("first_gathers")+1]))
                if seed in CHECKS:
                    controls.extend(rows)
                    if name in ("whole","mix"):
                        prior.extend(projected(row) for row in rows)
            require(len(first)==1,"initial opportunity changed")
            require(opening["before"]==opening["mix"] and opening["after"]==opening["bodies"],
                    "timing closure mismatch")
        require(next(reader,None) is None,"trailing linkage rows")
    return cases,controls,prior


def probes(cases,arms=ARMS):
    for name in arms:
        worlds = [v for (k,arm),v in cases.items() if arm==name]
        observed = [v for v in worlds if v["child"]]
        impossible = [v for v in observed if v["missing_rest"]]
        first = next((v["seed"] for v in impossible),0)
        yield dict(rule=name,n=len(worlds),observed=len(observed),absent=len(worlds)-len(observed),
                   no_exact_copy=sum(v["missing_copy"] for v in observed),
                   parents_without_rest=sum(v["missing_rest"] for v in observed),
                   pairs_without_rest=len(impossible),both_without_rest=sum(v["missing_rest"]==2 for v in impossible),
                   survived_without_rest=sum(v["alive4800"]>0 for v in impossible),first_seed=first)


def decisions(cases):
    for (seed,name),v in cases.items():
        if v["child"]:
            for side in SIDES:
                scores=rescore(v,v["first_closed"],side)
                for k,values in scores.items():
                    yield dict(seed=seed,rule=name,step=v["first_closed"],child=v["child"],
                               parent=v[side+"_id"],policy=k,action=values.index(max(values)),
                               **dict(zip(("rest","north","east","south","west","gather","attack"),values)))


def timing(cases,seeds=SEEDS):
    # Work in integers, then divide only the reported mean. A ±2
    # difference is one nonzero seed, never two observations.
    for endpoint in a.OUTCOMES:
        diffs = {"early":[], "late":[], "early_minus_late":[]}
        for seed in seeds:
            mix,before,after,bodies = (int(cases[seed,k][endpoint]>0)
                                       for k in ("mix","before","after","bodies"))
            diffs["early"].append(mix+before-after-bodies)
            diffs["late"].append(mix+after-before-bodies)
            diffs["early_minus_late"].append(2*(before-after))
        for contrast,values in diffs.items():
            r0=exact(values)
            r0["adjusted"]=min(1,6*r0["p"])
            r0["mean_difference"]/=2
            yield dict(contrast=contrast,endpoint=endpoint,**r0,
                       **dict(zip(("minus_one","minus_half","zero","plus_half","plus_one"),
                                  [values.count(i) for i in range(-2,3)])),
                       passed=int(r0["adjusted"]<0.05 and r0["wins"]>r0["losses"] and sum(values)>0))


def analyze(root,out):
    cases,controls,prior=read(root/"panel.csv")
    out.mkdir(parents=True)
    write(out/"origins.csv",cases.values())
    write(out/"totals.csv",a.totals(cases,ARMS))
    write(out/"effects.csv",a.effects(cases,SEEDS,PAIRS))
    write(out/"probes.csv",probes(cases))
    write(out/"decisions.csv",decisions(cases))
    write(out/"timing.csv",timing(cases))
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
    print("Verified 256 origins, 1,792 histories, 12 + 6 tests, all probes and 72 replay controls.")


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
            r.write(exe,args.out/"alt.csv",CHECKS,ARMS,PROOF)
    else:
        args.out.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory() as work:
            exe=r.build(Path(work),customize=customize)
            if args.one is not None:
                r.write(exe,args.out/("one-"+str(args.one)+".csv"),[SEEDS[args.one]],ARMS,PROOF)
            else:
                r.write(exe,args.out/"panel.csv",SEEDS,ARMS,PROOF)


if __name__=="__main__":
    main()
