"""Audit transfer prefixes and compare all common-future populations."""
import argparse
import csv
from pathlib import Path
if __package__:
    from .run import ARMS, a, cases, schedule, validate
else:
    from run import ARMS, a, cases, schedule, validate


def read(path, ref):
    data = {}
    with Path(path).open(newline="") as src:
        reader = csv.reader(src)
        a.require(next(reader,None)==a.HEADER, "header")
        for key in cases():
            rows = [next(reader, []) for _ in schedule(key[1])]
            result = validate(key,rows)
            for pair in result:
                if pair in ref[key] and pair[0] in ("source","hard"):
                    a.require(result[pair]==ref[key][pair], "shared history differs")
            data[key] = result
        a.require(next(reader,None) is None, "trailing rows")
    return data


def measurements(data):
    for (seed,arm), t in data.items():
        s = a.summary(t)
        for phase in ("hard","switch","short"):
            rule = arm if phase=="hard" else ("pool128" if arm=="own128" else "own128")
            for i in (4,16):
                if (phase,i) not in t:
                    continue
                def flow(k):
                    return sum(t[phase,j][k] for j in range(i-3,i+1))

                row = t[phase,i]
                yield dict(seed=seed, source=arm, future=rule, phase=phase, tick=57600+3600*i,
                           source_n=s["present"], source_width=s["width"], source_value=s["value"],
                           source_response=s["response"], source_breeders=s["breeders"],
                           active=row["active"], width=a.ratio(row["power"],row["active"]),
                           depth=a.ratio(row["deep"],row["active"]), breeders=flow("breeders"),
                           checks=flow("checks"), probes=flow("probes"),
                           response=a.ratio(flow("favors")-flow("avoids"),flow("probes")),
                           value=a.ratio(flow("credit")-flow("regret"),flow("checks")),
                           paid=a.ratio(flow("paid"),flow("decisions")))


def tests(data, skip):
    keys = a.KEYS[skip:]

    def compare(test, i, one, two):
        x,y = [[int(data[k,arm][phase,i]["active"]>0) for k in keys] for arm,phase in (one,two)]
        r = a.exact([p-q for p,q in zip(x,y)])
        r["adjusted"] = min(1,r["p"]*8)
        return dict(n=len(keys),test=test,tick=57600+3600*i,first=sum(x),second=sum(y),**r)

    for i in (4,16):
        for arm in ("pool128","free"):
            yield compare(arm+"_vs_own_in_own",i,(arm,"switch"),("own128","hard"))
    yield compare("pool_vs_own_in_pool",4,("pool128","hard"),("own128","switch"))
    for arm in ARMS:
        yield compare(arm+"_switched_vs_short",4,(arm,"switch"),(arm,"short"))


def analyze(panel, original, directory):
    data = read(panel,a.read(original))
    directory.mkdir(parents=True)
    a.write(directory/"origins.csv",measurements(data))
    a.write(directory/"effects.csv",(r for n in (0,4) for r in tests(data,n)))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("upkeep",type=Path)
    cli.add_argument("directory",type=Path)
    args = cli.parse_args()
    analyze(args.panel,args.upkeep,args.directory)
