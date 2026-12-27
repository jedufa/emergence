"""Describe paired outcomes on identical seeds, with no confirmatory tests."""
import argparse
import csv
from pathlib import Path
from statistics import mean

if __package__:
    from .study import seven, KEYS
else:
    from study import seven, KEYS

ARMS = ("hard", "repeat", "zero", "target", "older")
BASE_KEYS = [(seed, cap) for seed in seven.KEYS for cap in (6, 12)]


def ratio(a, b):
    return a/b if b else 0.


def origin(key, rule, data):
    last = data["source", 24]
    probes = [data["source", i] for i in range(22, 25)]
    active = last["active"]
    count = sum(r["probes"] for r in probes)
    net = sum(r["favors"]-r["avoids"] for r in probes)
    row = dict(seed=key[0], rule=rule, source_alive=int(active > 0),
               width=ratio(last["power"], active), silent_width=ratio(last["silent_power"], 2*active),
               wide=ratio(last["wide"], active), depth7=ratio(last["deep"], active),
               source_probes=count, signed=ratio(net, count), positive=int(net>0), negative=int(net<0),
               different=ratio(sum(r["different"] for r in probes), count))
    for phase in ARMS:
        windows = [data[phase, i] for i in range(1, 5)]
        row[phase+"_alive"] = int(windows[-1]["active"] > 0)
        row[phase+"_breeders"] = sum(r["breeders"] for r in windows)
        row[phase+"_ticks"] = sum(r["ticks"] for r in windows)
        row[phase+"_altered"] = ratio(sum(r["altered"] for r in windows),
                                      sum(r["decisions"] for r in windows))
    return row


def compare(first, second, name, x, y, expected=len(KEYS)):
    if not len(x) == len(y) == expected:
        raise ValueError("unpaired origin measurements")
    diff = [a-b for a, b in zip(x, y)]
    return dict(first=first, second=second, measure=name, n=len(x), left=mean(x), right=mean(y),
                difference=mean(diff), wins=sum(v>0 for v in diff),
                ties=diff.count(0), losses=sum(v<0 for v in diff))


def review(raw, baseline):
    # Seven's decoder enforces the header, clocks, row order, checks and EOF.
    runs = {"relay": dict(seven.decode(raw, KEYS)),
            "blank": dict(seven.decode(baseline, BASE_KEYS))}
    rows = {r: [origin(k, r, data[k]) for k in KEYS] for r, data in runs.items()}
    for rule in rows:
        for record in rows[rule]:
            for phase in ARMS:
                if record[phase+"_alive"] and not record["source_alive"]:
                    raise ValueError("resurrection")

    def values(rule, key):
        return [r[key] for r in rows[rule]]

    comparisons = []
    for metric in rows["relay"][0]:
        if metric not in ("seed", "rule"):
            comparisons.append(compare("relay", "blank", metric,
                                       values("relay", metric), values("blank", metric)))
    for rule in rows:
        for a, b in [("hard", s) for s in ARMS[1:]] + [("older", "target")]:
            for metric in ("alive", "breeders", "ticks"):
                comparisons.append(compare(rule+"_"+a, rule+"_"+b, metric,
                                           values(rule, a+"_"+metric), values(rule, b+"_"+metric)))
    # Descriptive histories for all origins. Never infer signs from an
    # intervened branch, whose probe is switched off by the protocol.
    for rule in rows:
        for index, (key, r) in enumerate(zip(KEYS, rows[rule])):
            trial = runs[rule][key]
            r["index"] = index
            for phase, parts in (("source", (22, 23, 24)), ("hard", (1, 2, 3, 4))):
                for name in ("probes", "favors", "avoids"):
                    r[phase+"_"+name] = sum(trial[phase, i][name] for i in parts)
                r[phase+"_deep"] = trial[phase, parts[-1]]["deep"]
                r[phase+"_population"] = trial[phase, parts[-1]]["active"]
            r["hard_signed"] = ratio(r["hard_favors"]-r["hard_avoids"], r["hard_probes"])
            for p in ("target", "older"):
                r[p+"_population"] = trial[p, 4]["active"]
    return rows["relay"] + rows["blank"], comparisons


def save(path, rows, check):
    if check:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(rows[0]) or list(reader) != [
                    {k: str(v) for k, v in r.items()} for r in rows]:
                raise ValueError(f"{path} does not match")
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("seven", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    origins, comparisons = review(args.folder/"relay.csv", args.seven)
    save(args.folder/"origins.csv", origins, args.check)
    save(args.folder/"comparisons.csv", comparisons, args.check)
    print("Verified 48 matched origins and every challenge.")
