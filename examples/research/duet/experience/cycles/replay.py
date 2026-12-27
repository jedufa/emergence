"""Reproduce the first path that crossed both preference thresholds in all three periods."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.cycles import run,analyze

INDEX=16
EXPECTED=("e172ee267b3cf5a0c656b6324d431e36df2c9a68bbb134ffb27861348789f564",
          "5e483ad6df19d739d5e021054e6d3a720b3ed342ae628703854ed06f07b4cafe")


def check(out):
    files=(out/"panel.csv",out/"garden.csv")
    if tuple(sha256(f.read_bytes()).hexdigest() for f in files)!=EXPECTED:
        raise ValueError("the trajectory differs from the original observations")
    key=run.KEYS[INDEX]
    data=analyze.records(*files,[key])
    if not all(analyze.strict(data,key,k) for k in ("live","own")):
        raise ValueError("preference criterion failed")
    return data


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    key=run.KEYS[INDEX]
    print("Selected after measurement. Prepared forager. Clock masked. Empty additional memory.")
    print("Starting",*key,flush=True)
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        d=args.out or tmp/"output"
        d.mkdir(parents=True)
        measured=run.one(run.build(tmp),key)
        for name,header,text in zip(("panel","garden"),(run.HEADER,run.GARDEN),measured):
            (d/(name+".csv")).write_bytes((",".join(header)+"\n"+text).encode())
        data=check(d)
        print("Positive means more gathering after an earlier gain. Negative favors a recent gain.")
        print(" Tick   Lag   Alive   In world   Standardized   Earlier effect   Recent effect")
        for r in data.values():
            print(f'{r["tick"]:6} {r["timing"]:>4} {r["active"]:7} {float(r["live"]):+10.3f}',
                  *(f'{float(r[k]):+14.3f}' for k in ("own","early_effect","recent_effect")))
        print("All 72 observation rows and six standardized assay rows reproduced.")


if __name__=="__main__":
    main()
