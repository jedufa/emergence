"""Independent paired replication of the two ways of appending one unit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.relay import study, score
from examples.research.duet.experience.seven import study as seven

KEYS = [(3560000033+30323*i, 12) for i in range(64)]


def run(root, jobs):
    root.mkdir(parents=True)
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(study.run, root/"relay.csv", jobs, KEYS)
        b = pool.submit(seven.run, root/"blank.csv", KEYS, jobs)
        a.result()
        b.result()


def effects(root):
    by_arm = {name: [score.origin(k, name, data)
                     for k, data in seven.decode(root/(name+".csv"), KEYS)]
              for name in ("relay", "blank")}
    a, b = by_arm.values()
    comparisons = [(metric, [x[metric] for x in a], [y[metric] for y in b])
                   for metric in ("hard_alive", "depth7", "signed")]
    for phase in ("repeat", "zero", "target"):
        comparisons.append(("versus_"+phase, [x["hard_alive"] for x in a],
                            [x[phase+"_alive"] for x in a]))
    results = []
    for metric, x, y in comparisons:
        row = score.compare("relay", "blank" if not metric.startswith("versus_")
                            else metric[7:], metric, x, y, expected=len(KEYS))
        p = seven.exact(row["wins"], row["losses"])
        results.append(dict(row, exact_p=p, family_p=min(1., p*len(comparisons))))
    return a+b, results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--jobs", type=int, choices=range(1, 5), default=1, help="workers per arm")
    args = cli.parse_args()
    if not args.check:
        run(args.folder, args.jobs)
    origins, results = effects(args.folder)
    score.save(args.folder/"origins.csv", origins, args.check)
    score.save(args.folder/"effects.csv", results, args.check)
    print("Verified 64 fresh paired origins.")


if __name__ == "__main__":
    main()
