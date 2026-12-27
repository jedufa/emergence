"""Tabulate an existing, fully checked anatomy replay. No simulations."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

if __package__:
    from . import anatomy, enumerate_paths
else:
    import anatomy, enumerate_paths


def read(path, reference):
    # This checks both complete panels, their ordered identities and every
    # archived shared counter before making any descriptive table.
    anatomy.check(path, reference)
    old = anatomy.f.load(reference)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    out = {}
    for model in (0, 1):
        for window, stage in ((1800, "own_start"), (5400, "own")):
            endpoint = old[anatomy.f.MODELS[model]][stage]
            block = []
            for r in rows:
                if int(r["model"]) != model or int(r["time"]) != window:
                    continue
                x = {k:int(v) for k,v in r.items()}
                i = len(block)
                if x["seed"] != int(endpoint["seed"][i]):
                    raise ValueError("unmatched endpoint")
                x["direct_individuals"] = int(endpoint["simple"][i])
                x["loop_individuals"] = int(endpoint["path"][i]) - x["direct_individuals"]
                x["other_individuals"] = x["alive"] - int(endpoint["path"][i])
                x["other_count"] = x["matched"] - x["coded"]
                x["other_up"] = x["prefer"] - x["direct_up"] - x["loop_up"]
                x["other_down"] = x["avoid"] - x["direct_down"] - x["loop_down"]
                if (min(x["other_up"],x["other_down"]) < 0 or
                        x["other_up"] + x["other_down"] > x["other_count"] or
                        x["inexact"] > x["direct_mismatch"] + x["loop_mismatch"]):
                    raise ValueError("inconsistent path decomposition")
                for name in anatomy.LABELS:
                    y = {k:x[name+"_"+k] for k in anatomy.FIELDS}
                    # A numerical mismatch can preclude recording an example.
                    if y["broken"] > y["mismatch"] and not y["uid"]:
                        raise ValueError("missing verified example")
                    kept = y["up"] - y["broken"]
                    if not kept <= y["off_up"] <= kept + y["count"] - y["up"]:
                        raise ValueError("impossible off response")
                    if y["uid"]:
                        validate_example(y,name,window)
                block.append(x)
            if len(block) != anatomy.f.N:
                raise ValueError("incomplete endpoint block")
            out[model,window] = block
    return out


def validate_example(y, name, window):
    lo, hi = (0, 1800) if window == 1800 else (1800, 7200)
    if not lo <= y["tick"] < hi or not 0 <= y["loss_action"] < 7 or y["age"] > y["tick"]:
        raise ValueError("example outside its observation window")
    gains = tuple(y[k] for k in ("u","v","a","b","c","d"))
    if enumerate_paths.classify(gains) != (name, 0, y["u"]):
        raise ValueError("example is not the indicated signed circuit")
    if y["current"]+1-abs(y["amount"])<1 or y["current"]+1+abs(y["amount"])>32767:
        raise ValueError("invalid matched energy")


def summary(blocks):
    for (model,window), block in blocks.items():
        for name in (*anatomy.LABELS, "other"):
            def value(r,k):
                return r[name+"_"+k]
            def count(key):
                return sum(value(x,key)>0 for x in block)
            fields = anatomy.FIELDS[:9]
            row = dict(model=model,window=window,kind=name,origins=len(block),
                       alive_origins=sum(r["alive"]>0 for r in block),
                       alive=sum(r["alive"] for r in block),
                       individuals=sum(value(r,"individuals") for r in block),
                       present=count("individuals"),
                       majority=sum(2*value(r,"individuals")>r["alive"] for r in block),
                       sampled=count("count"),prefer_origins=count("up"),
                       both_kinds=sum(bool(x["direct_count"] and x["loop_count"]) for x in block),
                       any_broken=sum(x["direct_broken"]+x["loop_broken"]>0 for x in block),
                       matched=sum(r["matched"] for r in block),
                       prefer=sum(r["prefer"] for r in block),avoid=sum(r["avoid"] for r in block),
                       inexact=sum(r["inexact"] for r in block))
            for k in fields:
                row[k] = (sum(value(r,k) for r in block)
                          if name!="other" or k in fields[:3] else "")
            classified = name!="other"
            row["broken_origins"] = count("broken") if classified else ""
            row["verified_examples"] = count("uid") if classified else ""
            row["new_off_up"] = row["off_up"]-row["up"]+row["broken"] if classified else ""
            row["mean_net_share"] = sum((value(r,"up")-value(r,"down")) /
                                         max(1,r["matched"]) for r in block)/len(block)
            row["mean_broken_share"] = (sum(value(r,"broken")/max(1,r["matched"])
                                             for r in block)/len(block) if classified else "")
            yield row


def examples(blocks):
    for (model, window),block in blocks.items():
        offset = 0 if model else 32
        for name in anatomy.LABELS:
            for x in block:
                if not x[name+"_uid"]:
                    continue
                y = {k:x[name+"_"+k] for k in anatomy.FIELDS[9:]}
                current = y["current"]
                low,high = current+1-abs(y["amount"]), current+1+abs(y["amount"])
                def partner(prior):
                    if name=="direct":
                        return y["v"]*(current-offset)
                    return y["c"]*y["u"]*(prior-offset)
                yield dict(model=model,window=window,kind=name,seed=x["seed"],host=x["host"],
                           **y,loss_prior=high,gain_prior=low,
                           loss_delta=y["u"]*(current-high),gain_delta=y["u"]*(current-low),
                           loss_partner=partner(high),gain_partner=partner(low))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("--flexible",type=Path,required=True)
    p.add_argument("--examples",action="store_true")
    args = p.parse_args()
    patterns = Counter(row[6] for row in enumerate_paths.records())
    if patterns != {"absent":713,"direct":8,"loop":8}:
        raise ValueError("unexpected wiring census")
    data = read(args.input,args.flexible)
    table = list(examples(data) if args.examples else summary(data))
    writer = csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
