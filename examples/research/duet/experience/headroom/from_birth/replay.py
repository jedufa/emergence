"""Match a fresh paid history, or check the old switch-only control and seed split."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.headroom.from_birth import run, analyze
from examples.research.duet.experience.headroom.replay import digest


def archived(root, receipt, path):
    raw = root/path
    run.require(sha256(raw.read_bytes()).hexdigest()==receipt["sha256"][path], "old hash "+path)
    return raw


def historical(root):
    receipt = json.loads((HERE.parents[1]/"OPPORTUNITY_MEASUREMENTS.json").read_text())
    seen = set()
    for panel in receipt["counts"]["panels"]:
        name = panel["panel"]
        path = archived(root, receipt, name if name.endswith(".csv") else name+"/panel.csv")
        with path.open(newline="") as src:
            seeds = {int(r["seed"]) for r in csv.DictReader(src) if r["phase"]=="source"}
        run.require(len(seeds)==panel["seeds"],"old seed count")
        seen.update(seeds)
    run.require(len(seen)==2296 and seen.isdisjoint(run.SEEDS),"overlapping seeds")
    expected = []
    seed = run.primary.SEEDS[0]
    with archived(root,receipt,"headroom/toll/panel.csv").open(newline="") as src:
        for record in csv.DictReader(src):
            if record["seed"]==str(seed) and record["phase"] in ("source","paid"):
                record.update(lag="7",arm="late",phase="hard" if record["phase"]=="paid" else "source")
                expected.append([record[k] for k in run.HEADER])
    run.require(len(expected)==28, "old window count")
    return seed, digest(run.HEADER,expected)


def current(lag, key):
    directory = "seven" if lag==7 else "five"
    with (HERE/directory/"origins.csv").open(newline="") as src:
        matches = [r for r in csv.DictReader(src)
                   if (int(r["lag"]),int(r["seed"]),r["arm"],r["phase"])==(lag,*key,"source")]
    run.require(len(matches)==1, "missing or repeated origin")
    return matches[0]["digest"]


def check(lag, key, expected, alternative):
    with tempfile.TemporaryDirectory() as work:
        rows = run.execute(run.build(Path(work),alternative),lag,key)
    data = analyze.validate(lag,key,rows)
    actual = digest(run.HEADER,rows)
    run.require(actual==expected, "different window observations")
    print(f"Matched {len(rows)} windows for lag {lag}, {key[0]} {key[1]}. "
          f"Final living {data['hard',4]['active']}. SHA-256 {actual}")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archived",type=Path,help="earlier archive data/ with the 16 main panels")
    cli.add_argument("--index",type=int,choices=range(24),default=0,metavar="INDEX")
    cli.add_argument("--lag",type=int,choices=(7,5),default=7)
    cli.add_argument("--arm",choices=run.ARMS,default="move")
    cli.add_argument("--alternative",action="store_true")
    args = cli.parse_args()
    if args.archived:
        if args.index or args.lag!=7 or args.arm!="move":
            cli.error("--archived fixes the historical seed and study")
        s,expected = historical(args.archived)
        check(7,(s,"late"),expected,args.alternative)
    else:
        key = run.SEEDS[args.index],args.arm
        check(args.lag,key,current(args.lag,key),args.alternative)
