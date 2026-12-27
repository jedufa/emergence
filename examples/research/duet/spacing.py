"""Independent matched-duration exposure and separate mutation interventions."""
import argparse
from pathlib import Path
import csv
import sys
if __package__:
    from . import absence, panel
else:
    import absence
    import panel

N = 96
MODES = ("both only_b no_mutation no_network no_native pulses ends middle recent last "
         "front uniform").split()
ORDER = [("shared",k) for k in ("before","probe","transfer")] + [
    (m,k) for m in MODES for k in absence.STEPS]


def seeds(i):
    return 910000021+2141*i,920000011+2017*i,1-2*(i%2),1-2*((i//2)%2)


def load(path):
    return absence.load(path,N,ORDER,seeds)


def effects(data):
    def alive(arm):
        return (data[arm,"transfer"]["alive"]>0).astype(int)
    def score(arm):
        return data[arm,"probe"]["a2"]/panel.DEN
    def contrast(x,y):
        return alive(x)-alive(y)
    return dict(
        pulses_vs_none=contrast("pulses","only_b"),
        pulses_vs_front=contrast("pulses","front"),
        pulses_vs_recent=contrast("pulses","recent"),
        pulses_vs_ends=contrast("pulses","ends"),
        pulses_vs_middle=contrast("pulses","middle"),
        pulses_vs_last=contrast("pulses","last"),
        pulses_vs_uniform=contrast("pulses","uniform"),
        recent_vs_front=contrast("recent","front"),
        nonew=contrast("no_mutation","only_b"),
        circuit_off=contrast("no_network","only_b"),
        native_off=contrast("no_native","only_b"),
        mutation_difference=contrast("no_network","no_native"),
        response_difference=score("no_network")-score("no_native"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=4)
    args = p.parse_args()
    if not args.score_only:
        absence.run(args.output,args.jobs,N,ORDER,seeds,Path(__file__).with_suffix(".cpp"))
    results = panel.summarize(effects(load(args.output)),seed=91477,draws=20000)
    w = csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
