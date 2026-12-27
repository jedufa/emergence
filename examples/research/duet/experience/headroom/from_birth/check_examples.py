"""Verify the six selected original case files against the entire lag-seven table."""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.headroom.from_birth import run, analyze


def verify(root):
    data = analyze.read(7,root/"origins.csv",run.SEEDS)
    # After seeing the results, select the largest three pre-challenge
    # responses, resolving ties by the fixed seed order.
    selected = sorted(run.SEEDS, key=lambda s:-data[s,"move","source"]["response"])[:3]
    paths = {(s,a):root/"examples"/f"{s}_{a}.csv" for s in selected for a in ("move","late")}
    run.require(set(paths.values())==set((root/"examples").glob("*.csv")),"wrong example selection")
    with (root/"origins.csv").open(newline="") as src:
        reference = {(int(r["seed"]),r["arm"],r["phase"]):r for r in csv.DictReader(src)}
    for (s,a),file in paths.items():
        for row in analyze.reduce_case(7,(s,a),file):
            run.require({k:str(v) for k,v in row.items()}==reference[s,a,row["phase"]],
                        "example differs from full panel")
    return selected


if __name__=="__main__":
    print("Matched paid and late cases for",*verify(HERE/"seven"))
