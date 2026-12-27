"""Check keys against prior archived panels and later local and paid-delay starts."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.headroom.from_birth import run as paid
from examples.research.duet.experience.opening.gradual import panel
from examples.research.duet.experience.opening.gradual.fresh import run as local
from examples.research.duet.experience.origin_link.independent import run
from examples.research.duet.experience.upkeep.run import require


def verify(data):
    receipt = json.loads((HERE.parents[1]/"OPPORTUNITY_MEASUREMENTS.json").read_text())
    seen = set()
    for entry in receipt["counts"]["panels"]:
        name = entry["panel"]
        if not name.endswith(".csv"):
            name += "/panel.csv"
        src = data/name
        require(sha256(src.read_bytes()).hexdigest()==receipt["sha256"][name], "different panel "+name)
        with src.open(newline="") as stream:
            seen.update(int(v["seed"]) for v in csv.DictReader(stream) if v["phase"] in ("source","hard"))
    require(len(seen)==2296,"historical keys")
    seen.update(panel.SEEDS+panel.REPEAT+local.SEEDS)
    seen.update(paid.SEEDS)
    require(len(run.SEEDS)==len(set(run.SEEDS))==1024 and not seen.intersection(run.SEEDS),"overlap")
    require(3950000000<=min(run.SEEDS)<=max(run.SEEDS)<3960000000,"unexpected range")
    print("All 1,024 origins distinct from",len(seen),"prior world keys.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    verify(cli.parse_args().data)
