"""Run one W32 history from empty memory to an exact inherited comparison."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import replay as simulate
from examples.research.duet.experience.origin_link import difference, trace
from examples.research.duet.experience.upkeep.analyze import require


def fingerprints(out):
    return {f.relative_to(out).as_posix(): sha256(f.read_bytes()).hexdigest()
            for group in ("res", "diff") for f in sorted((out/group).glob("*.csv"))}


def audit(raw, out):
    """Observe the completed history. Analysis never feeds back into the world."""
    observations = trace.read(raw)
    trace.summarize(*observations, out/"res")
    difference.analyze(*observations, out/"diff")
    reference = Path(__file__).with_name("replay.json")
    require(fingerprints(out) == json.loads(reference.read_text()), "transmission or detector table changed")
    with (out/"diff/chain.csv").open(newline="") as src:
        chain = list(csv.DictReader(src))
    print("\nOne surviving copy traced to founder", chain[0]["founder"], "side", chain[0]["founder_side"])
    print("  Step       Child   Copy  Retained change")
    for row in chain:
        if row["role"]:
            print(f"{row['step']:>6}  {row['uid']:>10}  {row['side']:>5}  {row['role']}")
    print("\nThe most recent reading is A, then B, then C. After clipping to 1,023,")
    print("unit 2 computes C minus B. A previous gain favors gathering over resting.")
    print("Verified 10 tables of inheritance, circuit expression and ancestry.")
    print("One selected history under a designed schedule. See OPPORTUNITY.md for population rates.")


def run(out, alternate=False):
    out.mkdir(parents=True)
    raw = out/"raw"
    simulate.replay(raw, shared=True, keep=True, alternate=alternate)
    audit(raw, out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="retain recordings and analysis in a NEW directory")
    cli.add_argument("--alternate", action="store_true", help="use separately coded mating eligibility")
    args = cli.parse_args()
    if args.out:
        run(args.out, args.alternate)
    else:
        with tempfile.TemporaryDirectory() as work:
            run(Path(work)/"one", args.alternate)


if __name__ == "__main__":
    main()
