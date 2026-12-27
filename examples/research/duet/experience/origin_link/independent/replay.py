"""Recreate one intact trajectory from its 256 founders with neither private branch."""
import argparse
import csv
import io
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.opening import follow, replay
from examples.research.duet.experience.opening.gradual import audit
from examples.research.duet.experience.origin_link import validation
from examples.research.duet.experience.origin_link.independent import run, verify
from examples.research.duet.experience.upkeep.run import require


def expected(index):
    source = io.StringIO(audit.join(HERE/"data",follow.HEADER).decode(),newline="")
    reader = csv.reader(source)
    require(next(reader,None)==follow.HEADER,"reporting header")
    for i in range(index+1):
        block = verify.restore(reader)
        require(all(int(r[follow.HEADER.index("seed")])==run.SEEDS[i] for r in block),"wrong seed")
    return [r for key,r in zip(follow.SPEC,block) if key in follow.SOLO]


def recreate(index, out, alternate=False, tapes=False):
    target = expected(index)
    seed = run.SEEDS[index]
    print(f"From tick zero, index {index}, seed {seed}, no private copies.",flush=True)
    t,_ = replay.run(out,(seed,validation.ARM),alternate=alternate,keep=tapes)
    require(replay.read_csv(out/"path.csv",follow.HEADER)==target,"intact replay drift")
    with (HERE/"data/states.csv").open(newline="") as src:
        states = {r["boundary"]:r for r in csv.DictReader(src) if int(r["seed"])==seed}
    ledger = replay.validate_ledger(out/"ledger.csv",t)
    for label,slot in validation.LABELS.items():
        cell = ledger[24 if label=="source" else 28]
        if t[slot]["active"]:
            require(cell[3]==states[label]["sha256"] and cell[1]==states[label]["bytes"],
                    "native frame drift")
        else:
            require(label not in states,"unexpected native frame")
    print("Completed step, living, cumulative births, deep, founder IDs in pedigree")
    births = 0
    for v in t.values():
        births += v["births"]
        print(v["start"]+v["ticks"],v["active"],births,v["deep"],v["any"])
    print("All 28 measurements and every available native boundary digest matched.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index",type=int,required=True)
    cli.add_argument("--out",type=Path,help="new directory for the ledger, path, family and witness tables")
    cli.add_argument("--tapes",action="store_true",help="also retain event and native tapes in --out")
    cli.add_argument("--alternate",action="store_true",help="second mate-choice implementation")
    args = cli.parse_args()
    if not 0<=args.index<len(run.SEEDS) or args.tapes and not args.out:
        cli.error("index 0–1023, and --tapes requires --out")
    if args.out:
        recreate(args.index,args.out,args.alternate,args.tapes)
    else:
        with tempfile.TemporaryDirectory() as work:
            recreate(args.index,Path(work)/"history",args.alternate)
