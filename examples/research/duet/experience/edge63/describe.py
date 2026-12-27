"""Descriptive summaries of repeated challenges for one source."""
import argparse
import csv
from pathlib import Path
from statistics import mean,median

if __package__:
    from . import study
else:
    import study


def describe(root):
    with (root/"panel.csv").open() as f:
        reader=csv.reader(f)
        if next(reader)!=study.HEADER:
            raise ValueError("unexpected header")
        rows=study.validate(reader)
    summary=list(study.summarize(rows))
    by_key={(x["arm"],x["weather"],x["mode"]):x for x in summary}
    print("Source at 57,600")
    for arm in study.ARMS[:2]:
        end=rows[arm,study.SEED,"source",24]
        print(arm,*(f"{k}={end[k]}" for k in ("active","negative","exact","tagged","continuous",
                                              "first_later","later","probes","favors","avoids")))
    print("Fresh fields using the complete circuit")
    for arm in study.ARMS[:2]:
        cases=[by_key[arm,key,"hard"] for key in study.FRESH]
        print(arm,"survived",sum(x["active"]>0 for x in cases),"/",len(cases),
              "median_ticks",median(x["ticks"] for x in cases))
        for k in ("active","ticks","breeders","final_breeders","net"):
            print(k,"mean",mean(x[k] for x in cases))
        for k in ("probes","favors","avoids"):
            print(k,"pooled",sum(x[k] for x in cases))
    for k in ("active","ticks","breeders"):
        d=[by_key["intact",seed,"hard"][k]-by_key["prevent",seed,"hard"][k]
           for seed in study.FRESH]
        print(k,"intact higher/equal/lower",sum(x>0 for x in d),d.count(0),sum(x<0 for x in d))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    describe(p.parse_args().root)
