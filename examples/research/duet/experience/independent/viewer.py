"""Build a self-contained, offline reader for the recorded 96 strict transfers."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

SHA="f8f13d0673401240884002e2a6c18254191c36ecd663fe9f10ac4debb730bec7"


def histories(raw):
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("use the original independent/fresh.csv for this reader")
    curves=[]
    rows=list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    for j in range(96):
        case=rows[48*j:48*j+48]
        stages={(int(r["phase"]),r["stage"]):r for r in case}
        line=[]
        for i in range(1,25):
            r=stages[i,"source"]
            line.append([int(r[x]) for x in ("compares","alive","births","breeders")])
        def test(t,k):
            start,end=stages[t,k+"_start"],stages[t,k]
            return [int(start["births"]),int(start["alive"]),int(end["breeders"]),int(end["alive"])]
        trials=[test(6,"ongoing"),test(24,"ongoing"),test(24,"same_on"),test(24,"cut_on")]
        curves.append(dict(seed=int(r["seed"]),host=int(r["host"]),line=line,trials=trials))
    return curves


def build(path):
    data=histories(path.read_bytes())
    template=Path(__file__).with_name("reader.html").read_text(encoding="utf-8")
    if template.count("/* DATA */[]")!=1:
        raise ValueError("missing data insertion point")
    return template.replace("/* DATA */[]",json.dumps(data,separators=(",",":")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    html=build(args.panel)
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        f.write(html)
