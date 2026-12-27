"""Verify that these keys are disjoint from the prior 16 main panels and two local panels."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.opening.gradual import panel
from examples.research.duet.experience.opening.gradual.fresh import run
from examples.research.duet.experience.upkeep.run import require


def verify(data):
    receipt = json.loads((HERE.parents[2]/"OPPORTUNITY_MEASUREMENTS.json").read_text())
    seen = set()
    for entry in receipt["counts"]["panels"]:
        name = entry["panel"]
        if not name.endswith(".csv"):
            name += "/panel.csv"
        src = data/name
        require(sha256(src.read_bytes()).hexdigest()==receipt["sha256"][name], "changed panel "+name)
        with src.open(newline="") as stream:
            seen.update(int(r["seed"]) for r in csv.DictReader(stream) if r["phase"] in ("source","hard"))
    require(len(seen)==2296,"historical keys")
    seen.update(panel.SEEDS+panel.REPEAT)
    require(len(seen)==2368 and len(set(run.SEEDS))==256 and not seen.intersection(run.SEEDS), "seed overlap")
    print("All 256 seeds distinct from 2,296 archived and 72 earlier local origins.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    verify(cli.parse_args().data)
