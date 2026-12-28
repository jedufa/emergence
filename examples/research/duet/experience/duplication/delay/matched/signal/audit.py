"""Verify all four CPU tables, then recompute the sole registered survival test."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[7]))
from examples.research.duet.experience.duplication.delay.matched.signal import run

DATA = HERE/"data"
study, a, check, N = run.study, run.a, run.check, run.N
SCALE = 10**10


def lower(count):
    """Round a 97.5% Clopper-Pearson lower endpoint outwards on a 1e-10 grid."""
    if not count:
        return 0
    # Invert P(X >= count) = 0.0125 with exact integers only.
    lo, hi = 0, SCALE
    while hi-lo>1:
        mid = (lo+hi)//2
        numerator = sum(comb(N,k)*mid**k*(SCALE-mid)**(N-k) for k in range(count,N+1))
        if 80*numerator <= SCALE**N:
            lo = mid
        else:
            hi = mid
    return lo


def primary(wins, losses, both, neither):
    check(all(type(x) is int and x>=0 for x in (wins,losses,both,neither))
          and wins+losses+both+neither==N, "invalid paired counts")
    d = wins+losses
    tail = sum(comb(d,j) for j in range(min(wins,losses)+1))
    p = min(Fraction(1), Fraction(2*tail, 1 << d))
    # Upper(x) = 1 - lower(N-x). Subtract the opposite bounds of the two margins.
    lo = lower(wins)+lower(N-losses)-SCALE
    hi = SCALE-lower(N-wins)-lower(losses)
    return dict(assigned=N, intake_only=wins, silent_only=losses, both=both, neither=neither,
                difference_pp=100*(wins-losses)/N, conservative_95_pp=[100*lo/SCALE, 100*hi/SCALE],
                p=float(p), passed=wins>losses and p<Fraction(1,20))


def describe(rows):
    def sums(columns):
        return {key:sum(r[key] for r in rows) for key in columns}

    return dict(run.previous.group(rows),
                opening_survivors=sum(r["at2400"]>0 for r in rows),
                development=sums((*a.COSTS,*a.EVENTS,"samples","changed","timing","both")),
                challenge=sums(("normal_paid","normal_extra","late_samples","late_changed","late_timing")),
                world_ticks=sum(r["ticks"]+sum(r[b+"_ticks"] for b in a.BRANCHES) for r in rows),
                decisions=sum(r["decisions"]+sum(r[b+"_decisions"] for b in a.BRANCHES) for r in rows))


def reduce(intake, silent):
    check(len(intake)==len(silent)==N, "incomplete assignment")
    pairs = []
    counts = {(i,s):0 for i in (0,1) for s in (0,1)}
    for key, left, right in zip(run.assignments(), intake, silent, strict=True):
        check(study.key(left)==study.key(right)==key, "mispaired founders")
        run.silent_check(right)
        i, s = int(left["normal_active"]>0), int(right["normal_active"]>0)
        counts[i,s] += 1
        pairs.append(dict(idx=key[0], seed=key[1], field=key[2], intake=i, silent=s, difference=i-s))
    primary_result = primary(counts[1,0], counts[0,1], counts[1,1], counts[0,0])
    return primary_result, run.table(pairs, pairs[0].keys())


def verify(folder=DATA, record=False):
    folder = Path(folder).resolve()
    check(not record or not folder.is_relative_to(study.ROOT), "record outside the source checkout")
    frozen = run.identity()
    names = ["identity.json"]+[prefix+label+".csv" for label in frozen["sources"] for prefix in ("","controls-")]
    digests = {name:run.digest(folder/name) for name in names}
    check((folder/"identity.json").read_bytes()==run.encoded(frozen), "identity drift")
    controls = run.controls()
    panels = {}
    for arm in run.ARMS:
        for mode in study.MODES:
            label = f"{arm}-{mode}"
            reference = run.table(controls[arm], a.HEADER)
            check((folder/f"controls-{label}.csv").read_bytes()==reference, "incorrect controls "+label)
            path = folder/(label+".csv")
            rows = study.checked_table(path, run.assignments())
            check(path.read_bytes()==run.table(rows, a.HEADER), "noncanonical table "+label)
            if mode=="main":
                panels[arm] = rows
            else:
                check(rows==panels[arm], "alternate disagreement "+arm)
    test, pairs = reduce(panels["intake"], panels["silent"])
    summary = dict(schema="duet.delay.signal.v1", registration=frozen["registration"], primary=test,
                   arms={k:describe(rows) for k,rows in panels.items()},
                   assigned=2*N, alternate_rows=2*N, sha256={**digests, "pairs.csv":sha256(pairs).hexdigest()},
                   scope="All assigned founders, intact original field at 72000. One exact two-sided sign test "
                         "with positive prediction. All other fields, branches and counters are descriptive.")
    check(run.identity()==frozen and all(run.digest(folder/name)==h for name,h in digests.items()),
          "input changed during audit")
    for name, blob in (("pairs.csv",pairs),("summary.json",run.encoded(summary))):
        if record:
            run.native.save(folder/name, blob)
        check((folder/name).read_bytes()==blob, "derived evidence drift "+name)
    return summary


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=DATA)
    cli.add_argument("--record", action="store_true", help="create missing derived files in a private replay")
    args = cli.parse_args()
    print(json.dumps(verify(args.folder, args.record), sort_keys=True, separators=(",",":")))
