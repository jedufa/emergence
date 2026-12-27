"""Check the inactive native trait block and reassort the traits that are read."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.assembly import run, analyze as a, linkage as study
from examples.research.duet.experience.upkeep.analyze import require, write

ARMS = ("loose","both")
BASE = dict(loose="bodies",both="mix")
PAIRS = (("loose","bodies"),("both","mix"),("both","loose"))
INERT = (("bodies","split"),("mix","weights"))
PREFIX = study.HEADER.index("prefix")
INITIAL = slice(study.HEADER.index("rich"),study.HEADER.index("first_gathers")+1)


def customize(cu,alt):
    flags=study.customize(cu,alt)
    flags.append("-DASSEMBLY_ACTIVE")
    if alt:
        # Apply the changed copies in linkage::recopy after the native tick.
        return flags
    old="""                const int locus = linked_locus - kPolicyLoci;
                traits[trait_allele_index(0, locus, child)] =
                    traits[trait_allele_index(hap_a, locus, parent_a)];
                traits[trait_allele_index(1, locus, child)] =
                    traits[trait_allele_index(hap_b, locus, parent_b)];"""
    new="""                const int locus = linked_locus - kPolicyLoci;
                int first=hap_a, second=hap_b;
                if ((locus>=1 && locus<=4) || locus==6) {
                    const auto* uids=field<std::uint64_t>(row,kAgentIdOffset);
                    const auto pick=child_recombination_bits(
                        tick_rng_key,child_id,uids[parent_a],uids[parent_b],16+locus);
                    first=pick & 1;
                    second=(pick>>1) & 1;
                }
                traits[trait_allele_index(0, locus, child)] =
                    traits[trait_allele_index(first, locus, parent_a)];
                traits[trait_allele_index(1, locus, child)] =
                    traits[trait_allele_index(second, locus, parent_b)];"""
    cu.write_text(run.screen.replace(cu,cu.read_text(),old,new))
    return flags


def same_observations(first,second):
    # Rule, state and prefix are the only exceptions. The full row images
    # include all copies and expressions of traits, including inert ones.
    require(len(first)==len(second)==len(study.HEADER) and
            first[2:PREFIX]==second[2:PREFIX] and first[PREFIX+1:]==second[PREFIX+1:],
            "inactive trait changed a measurement")


def inert_checks(path):
    counters={pair:[0,0,0] for pair in INERT}
    with path.open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==study.HEADER,"original linkage header")
        for _ in study.SEEDS:
            group={arm:[next(reader,[]),next(reader,[])] for arm in study.ARMS}
            for pair,hits in counters.items():
                x,y=pair
                for i,(u,v) in enumerate(zip(group[x],group[y])):
                    same_observations(u,v)
                    hits[1+i]+=u[1]!=v[1]
                    if not i:
                        hits[0]+=u[PREFIX]!=v[PREFIX]
        require(next(reader,None) is None,"trailing original data")
    for (u,v),counts in counters.items():
        yield dict(first=u,second=v,matched=len(study.SEEDS),
                   different_prefix=counts[0],different_2400=counts[1],different_4800=counts[2])


def read(path,cases):
    controls=[]
    with (path.parent.parent/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        next(reader)
        found={}
        for seed in study.SEEDS:
            for name in study.ARMS:
                row=next(reader)
                if name in BASE.values():
                    found[seed,name]=row[INITIAL]
                next(reader)
    with path.open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==study.HEADER,"active header")
        for seed in study.SEEDS:
            for name in ARMS:
                rows=[next(reader,[]) for _ in range(2)]
                require(all(len(row)==len(study.HEADER) and row[0]==name for row in rows),
                        "active arm or size")
                alias=BASE[name]
                v=study.validate(seed,alias,[[alias,*row[1:]] for row in rows])
                require(rows[0][INITIAL]==found[seed,alias],"initial actions differ")
                v["rule"]=name
                cases[seed,name]=v
                if seed in study.CHECKS:
                    controls.extend(rows)
        require(next(reader,None) is None,"trailing active data")
    return controls


def analyze(root,out):
    base=root.parent/"panel.csv"
    cases,_,_=study.read(base)
    controls=read(root/"panel.csv",cases)
    extra={key:v for key,v in cases.items() if key[1] in ARMS}
    out.mkdir(parents=True)
    write(out/"inert.csv",inert_checks(base))
    write(out/"origins.csv",extra.values())
    write(out/"totals.csv",a.totals(extra,ARMS))
    write(out/"effects.csv",a.effects(cases,study.SEEDS,PAIRS))
    write(out/"probes.csv",study.probes(extra,ARMS))
    write(out/"decisions.csv",study.decisions(extra))
    return controls


def verify(root):
    root=Path(root)
    with tempfile.TemporaryDirectory() as work:
        out=Path(work)/"tables"
        controls=analyze(root,out)
        for f in out.iterdir():
            require(f.read_bytes()==(root/"res"/f.name).read_bytes(),"changed "+f.name)
        with (root/"alt.csv").open(newline="") as src:
            require(list(csv.reader(src))==[study.HEADER,*controls],"different active alternate run")
    print("Verified 512 inactive-block pairs, 512 active histories, 6 comparisons and 16 controls.")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--alternate",action="store_true")
    group.add_argument("--verify",action="store_true")
    group.add_argument("--analyze",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify(args.out)
    elif args.analyze:
        analyze(args.out,args.out/"res")
    else:
        args.out.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory() as work:
            exe=run.build(Path(work),args.alternate,customize=customize)
            keys=study.CHECKS if args.alternate else study.SEEDS
            path=args.out/("alt.csv" if args.alternate else "panel.csv")
            run.write(exe,path,keys,ARMS,study.PROOF)


if __name__=="__main__":
    main()
