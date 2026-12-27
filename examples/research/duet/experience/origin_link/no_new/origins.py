"""Check the assigned range and keys against historical panels and more recent suites."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.aperiodic import duration
from examples.research.duet.experience.carry_fresh import run as carry
from examples.research.duet.experience.fertility import run as fertility
from examples.research.duet.experience.filters.inheritance import later, resilience, streams, timing
from examples.research.duet.experience.headroom.from_birth import run as paid
from examples.research.duet.experience.opening.gradual import panel
from examples.research.duet.experience.opening.gradual.fresh import run as local
from examples.research.duet.experience.origin_link.independent import run as previous
from examples.research.duet.experience.origin_link.no_new import run
from examples.research.duet.experience.upkeep.run import require


def recent():
    with (previous.HERE/"data/origins.csv").open(newline="") as src:
        require([int(v["seed"]) for v in csv.DictReader(src)]==previous.SEEDS,"previous 1024 keys")
    old = set(panel.SEEDS+panel.REPEAT+local.SEEDS)
    for keys in (paid.SEEDS,previous.SEEDS,carry.SEEDS,fertility.SEEDS,fertility.FRESH,
                 streams.KEYS,timing.KEYS,timing.ORIGINS,later.KEYS,[later.ORIGINAL],
                 resilience.FUTURES,[v[0] for v in duration.CASES]):
        old.update(keys)
    return old


def historical(folder):
    receipt = json.loads((HERE.parents[1]/"OPPORTUNITY_MEASUREMENTS.json").read_text())
    seen = set()
    for entry in receipt["counts"]["panels"]:
        name = entry["panel"]
        if not name.endswith(".csv"):
            name += "/panel.csv"
        src = folder/name
        require(sha256(src.read_bytes()).hexdigest()==receipt["sha256"][name],"different panel "+name)
        with src.open(newline="") as stream:
            seen.update(int(v["seed"]) for v in csv.DictReader(stream) if v["phase"] in ("source","hard"))
    require(len(seen)==2296,"historical keys")
    return seen


def verify(folder=None):
    seen = recent()
    if folder:
        seen.update(historical(folder))
    require(len(run.SEEDS)==len(set(run.SEEDS))==1024 and not seen.intersection(run.SEEDS),"overlap")
    require(3860000000<=min(run.SEEDS)<=max(run.SEEDS)<3880000000,"unexpected range")
    print("All 1,024 origins distinct from",len(seen),"checked origin and field keys.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path,nargs="?")
    verify(cli.parse_args().data)
