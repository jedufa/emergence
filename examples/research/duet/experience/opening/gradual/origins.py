"""Optional seed-disjointness check against the 16 earlier opportunity panels."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.opening.gradual import panel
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
            seeds = {int(r["seed"]) for r in csv.DictReader(stream) if r["phase"] in ("source","hard")}
        require(len(seeds)==entry["seeds"] and len(seeds-seen)==entry["added_seeds"], "seed count "+name)
        seen.update(seeds)
    fresh = set(panel.SEEDS+panel.REPEAT)
    require(len(seen)==2296 and len(fresh)==72 and not seen & fresh, "shared origin")
    print("All 72 seeds are distinct from the 2,296 in the 16 archived panels.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    verify(cli.parse_args().data)
