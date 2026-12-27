"""Reconstruct one selected unbranched history without evidence files."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.assembly import run, analyze, linkage

# Earliest surviving origin in each illustrated main arm. The separate
# probe prioritizes an ordinary choice for which all four alternatives fail.
CASES = {
    "founder": (4180573437, "cda089a8f3c18e95ba9ef025ba39407f91241ae5dde3a2bd3ce9c75239e134bf"),
    "mix": (4180011060, "7d62c2734c36ce0c809e20ab52c7aff1f1170472ff1ebc7bbd6887eb20c99836"),
    "whole": (4181179922, "2e3378d50b5479ed579c64213fb0e86e5af7352e37b379e8dd125d6aa58ef5ee"),
    "after": (4200186154, "cf923ff4287614e4f73ce16b80ddd6a9ab3990f4ec9d00e4a7fbc82412f43b6a"),
    "probe": (4201051125, "ec6db561b967a1765042c6302d6b31cbb1b85dd69289cbc478ab5f595c1ed585"),
}
ACTIONS = ("rest","north","east","south","west","gather","attack")


def digest(rows):
    return sha256("".join(",".join(row)+"\n" for row in rows).encode()).hexdigest()


def validate(name,rows):
    seed,expected=CASES[name]
    if name in ("probe","after"):
        v=linkage.validate(seed,"after" if name=="after" else "mix",rows)
    else:
        v=analyze.validate(seed,name,rows)
    run.require(digest(rows)==expected,"history differs from the selected archived example")
    return v


def selected(panel,probe=False):
    """Choose one example per arm in panel order, independent of the hash."""
    header=linkage.HEADER if probe else run.HEADER
    with Path(panel).open(newline="") as src:
        reader=csv.reader(src)
        run.require(next(reader,None)==header,"panel header")
        found={}
        seeds,arms=(linkage.SEEDS,linkage.ARMS) if probe else (run.SEEDS,run.ARMS)
        for seed in seeds:
            for arm in arms:
                rows=[next(reader,[]),next(reader,[])]
                run.require(all(len(row)==len(header) and row[0]==arm and
                                row[header.index("seed")]==str(seed) and row[header.index("part")]==str(i)
                                for i,row in enumerate(rows,1)), "selection panel order")
                if probe and arm=="after" and "after" not in found:
                    v=linkage.validate(seed,arm,rows)
                    if v["missing_rest"]==2:
                        found["after"]=rows
                if probe and arm=="mix" and "probe" not in found:
                    v=linkage.validate(seed,arm,rows)
                    if v["alive4800"] and v["missing_rest"]:
                        found["probe"]=rows
                if not probe and arm in ("founder","whole","mix") and int(rows[1][header.index("active")]):
                    found.setdefault(arm,rows)
        run.require(next(reader,None) is None,"trailing selection data")
    return found


def verify(root):
    root=Path(root)
    examples=selected(root/"panel.csv") | selected(root/"linkage/panel.csv",True)
    run.require(examples.keys()==CASES.keys(),"selected examples missing")
    for name,rows in examples.items():
        validate(name,rows)
    print("All five selected history digests and selection rules match the archive.")


def report(name,v):
    print(f"Seed {v['seed']} under {v['rule']}. No mutation or added memory.")
    print(f"Step 2400  population {v['alive2400']}  prior births {v['births']}")
    print(f"Step 4800  population {v['alive4800']}  ordinary births {v['later_births']}")
    print(f"First ordinary birth to two agents born after closure at step {v['first_closed']}.")
    if not v["alive4800"]:
        print(f"Extinction at step {v['elapsed']}.")
    if name in ("probe","after") and v["child"]:
        for side in linkage.SIDES:
            print(f"Parent {v[side+'_id']} of child {v['child']} had {v[side+'_energy']} energy.")
            scores=linkage.rescore(v,v["first_closed"],side)
            print("  policy    "+" ".join(f"{key:>7}" for key in ACTIONS)+"    chosen")
            for key,vals in scores.items():
                action=ACTIONS[vals.index(max(vals))]
                print(f"  {key:<10}"+" ".join(f"{x:7}" for x in vals)+f"    {action}")
        print(f"Parents unable to rest under any intact pair of copies  {v['missing_rest']}/2")
    print("Both complete observations and recorded state digests match.")


def play(name):
    seed,_=CASES[name]
    probe=name in ("probe","after")
    with tempfile.TemporaryDirectory() as work:
        exe=run.build(Path(work),customize=linkage.customize if probe else None)
        rows=run.execute(exe,seed,"mix" if name=="probe" else name,linkage.PROOF if probe else ())
    report(name,validate(name,rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--verify",type=Path,metavar="ASSEMBLY_DATA")
    for key in ("founder","mix","whole","after"):
        group.add_argument("--"+key,action="store_const",dest="name",const=key)
    args=cli.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        play(args.name or "probe")
